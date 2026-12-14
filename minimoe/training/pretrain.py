import argparse,json,os,time,math,random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,DistributedSampler
from minimoe.models.transformer import LM,Config
from minimoe.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    restore_rng_state
)
from torch.utils.tensorboard import SummaryWriter


@torch.inference_mode()
def validate(model, loader, device, dtype, precision):
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        with torch.autocast(
            device.type,
            dtype=dtype,
            enabled=precision != 'fp32'
        ):
            r = model(x, y)

        n = (y != -100).sum().item()
        total_loss += r['ce'].float().item() * n
        total_tokens += n

    model.train(was_training)

    loss = total_loss / total_tokens
    return loss, math.exp(loss)


class Packed(Dataset):
    def __init__(self, path, split):
        from bisect import bisect_right

        self.path = Path(path)
        self.mode = None
        self.bisect_right = bisect_right

        manifest_path = self.path / "manifest.json"
        packed_path = self.path / f"{split}_tokens.npy"

        if split == "train" and manifest_path.exists():
            self.mode = "sharded"

            meta = json.loads(
                (self.path / "meta.json").read_text()
            )

            manifest = json.loads(
                manifest_path.read_text()
            )

            self.shards = []
            self.offsets = [0]

            for item in manifest:
                arr = np.load(
                    self.path / item["file"],
                    mmap_mode="r"
                )

                assert arr.dtype == np.uint16
                assert arr.shape == (
                    item["rows"],
                    meta["context"] + 1
                )

                self.shards.append(arr)
                self.offsets.append(
                    self.offsets[-1] + len(arr)
                )

            self.size = self.offsets[-1]

            assert self.size * meta["context"] == (
                meta["statistics"]["train"]["total_tokens"]
            )

        elif packed_path.exists():
            self.mode = "packed"

            self.packed = np.load(
                packed_path,
                mmap_mode="r"
            )

            self.size = len(self.packed)

        else:
            self.mode = "legacy"

            self.x = np.load(
                self.path / f"{split}_x.npy",
                mmap_mode="r"
            )

            self.y = np.load(
                self.path / f"{split}_y.npy",
                mmap_mode="r"
            )

            self.size = len(self.x)

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if i < 0:
            i += self.size

        if not 0 <= i < self.size:
            raise IndexError(i)

        if self.mode == "sharded":
            shard_id = self.bisect_right(
                self.offsets, i
            ) - 1

            local_id = i - self.offsets[shard_id]

            seq = torch.tensor(
                self.shards[shard_id][local_id],
                dtype=torch.long
            )

            return seq[:-1], seq[1:]

        if self.mode == "packed":
            seq = torch.tensor(
                self.packed[i],
                dtype=torch.long
            )

            return seq[:-1], seq[1:]

        return (
            torch.tensor(self.x[i], dtype=torch.long),
            torch.tensor(self.y[i], dtype=torch.long)
        )


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--data',required=True); p.add_argument('--out',required=True); p.add_argument('--init'); p.add_argument('--steps',type=int,default=1000); p.add_argument('--batch',type=int,default=2); p.add_argument('--accum',type=int,default=8); p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--precision',choices=['fp32','bf16','fp16'],default='bf16'); p.add_argument('--zero',type=int,choices=[0,1,2],default=0); p.add_argument('--deepspeed',action='store_true'); p.add_argument('--local_rank',type=int,default=-1); p.add_argument('--seed',type=int,default=42); p.add_argument('--eval_interval',type=int,default=100); p.add_argument('--save_interval',type=int,default=500); p.add_argument('--resume'); p.add_argument('--resume_interval',type=int,default=0); p.add_argument('--keep_checkpoints',type=int,default=2); p.add_argument('--stop_after',type=int,default=0); p.add_argument('--deterministic',action='store_true'); a=p.parse_args()
    if a.resume and a.init:
        raise ValueError('Cannot use --resume and --init together')

    if a.deepspeed and (a.resume or a.resume_interval):
        raise ValueError('Native resume is not supported with DeepSpeed')

    if a.keep_checkpoints < 1:
        raise ValueError('keep_checkpoints must be >= 1')

    rank=int(os.getenv('RANK',0)); world=int(os.getenv('WORLD_SIZE',1)); local=int(os.getenv('LOCAL_RANK',0)); device=torch.device('cuda',local) if torch.cuda.is_available() else torch.device('cpu')
    if world>1 and not a.deepspeed: raise ValueError('Use --deepspeed for multi-GPU')
    if device.type=='cuda': torch.cuda.set_device(device)
    if device.type=='cpu' and a.precision=='fp16': raise ValueError('CPU fp16 unsupported in this trainer')
    if a.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    c=Config(**json.load(open(a.config))); meta=json.load(open(Path(a.data)/'meta.json')); c.vocab_size=meta['vocab_size']; assert meta['context']<=c.context
    model=LM(c).to(device)
    if a.init: model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True)['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.1); warmup=max(1,int(a.steps*.05))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: min(1,(s+1)/warmup) if s<warmup else .1+.9*(1+math.cos(math.pi*(s-warmup)/max(1,a.steps-warmup)))/2)
    engine=None
    if a.deepspeed:
        import deepspeed
        cfg={'train_micro_batch_size_per_gpu':a.batch,'gradient_accumulation_steps':a.accum,'gradient_clipping':1.,'zero_optimization':{'stage':a.zero},'bf16':{'enabled':a.precision=='bf16'},'fp16':{'enabled':a.precision=='fp16'}}
        engine,opt,_,sched=deepspeed.initialize(model=model,optimizer=opt,lr_scheduler=sched,config=cfg)
    ds=Packed(a.data,'train'); sampler=DistributedSampler(ds,num_replicas=world,rank=rank,seed=a.seed) if world>1 else None
    data_generator = torch.Generator().manual_seed(a.seed)

    loader = DataLoader(
        ds,
        batch_size=a.batch,
        sampler=sampler,
        shuffle=sampler is None,
        generator=data_generator
    )

    epoch = 0
    batch_cursor = 0

    epoch_generator_state = data_generator.get_state()
    it = iter(loader)

    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[a.precision]; scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and a.precision=='fp16' and engine is None)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    # Periodic validation is enabled for native single-GPU training.
    writer = SummaryWriter(str(out/'tensorboard')) if rank==0 else None
    val_loader = None
    best_loss = float('inf')
    cumulative_tokens = 0

    if world == 1 and engine is None and a.eval_interval > 0:
        val_loader = DataLoader(
            Packed(a.data, 'val'),
            batch_size=a.batch,
            shuffle=False
        )

    start_step = 0

    if a.resume:
        state = load_checkpoint(
            a.resume, model, opt, sched, scaler
        )

        if state['config'] != asdict(c):
            raise ValueError('Model config mismatch')

        for key in [
            'steps', 'batch', 'accum',
            'lr', 'precision', 'seed', 'eval_interval'
        ]:
            if state['args'][key] != getattr(a, key):
                raise ValueError(f'Resume argument mismatch: {key}')

        if Path(state['args']['data']).resolve() != Path(a.data).resolve():
            raise ValueError('Resume dataset mismatch')

        start_step = state['step']
        epoch = state['epoch']
        batch_cursor = state['batch_cursor']
        best_loss = state['best_loss']
        cumulative_tokens = state['cumulative_tokens']

        epoch_generator_state = state['epoch_generator_state']
        data_generator.set_state(epoch_generator_state)

        if sampler:
            sampler.set_epoch(epoch)

        it = iter(loader)

        for _ in range(batch_cursor):
            next(it)

        # 恢复日志，防止中断后的重复记录
        for filename in ['train.jsonl', 'val.jsonl']:
            path = out / filename

            if path.exists():
                records = [
                    json.loads(line)
                    for line in path.read_text().splitlines()
                    if line.strip()
                ]

                records = [
                    r for r in records
                    if r['step'] <= start_step
                ]

                path.write_text(
                    ''.join(
                        json.dumps(r) + chr(10)
                        for r in records
                    )
                )

        if writer is not None:
            writer.close()
            writer = SummaryWriter(
                str(out/'tensorboard'),
                purge_step=start_step+1
            )

        restore_rng_state(state['rng'])

        del state

        print(
            f'Resumed: step={start_step}, epoch={epoch}, '
            f'batch_cursor={batch_cursor}',
            flush=True
        )

    end_step = min(a.steps, a.stop_after) if a.stop_after else a.steps

    for step in range(start_step, end_step):
        start=time.perf_counter(); ce=0.; aux=0.; z_loss=0.; tokens=0; counts=[]
        for _ in range(a.accum):
            try: x,y=next(it)
            except StopIteration:
                epoch+=1
                if sampler: sampler.set_epoch(epoch)
                batch_cursor = 0
                epoch_generator_state = data_generator.get_state()
                it=iter(loader); x,y=next(it)

            batch_cursor += 1
            x,y=x.to(device),y.to(device); tokens+=x.numel()
            with torch.autocast(device.type,dtype=dtype,enabled=engine is None and a.precision!='fp32'):
                r=(engine if engine is not None else model)(x,y)
            ce+=r['ce'].detach().float().item()/a.accum
            aux+=r['aux'].detach().float().item()/a.accum; z_loss+=r['z_loss'].detach().float().item()/a.accum
            if r['counts']: counts.append(torch.stack(r['counts']))
            if engine is not None: engine.backward(r['loss']); engine.step()
            else: scaler.scale(r['loss']/a.accum).backward()
        if engine is None:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if device.type=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        # Aggregate rank statistics, use slowest rank for throughput.
        stats=torch.tensor([ce,tokens,aux,z_loss],device=device,dtype=torch.float64); duration=torch.tensor(elapsed,device=device); peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,device=device,dtype=torch.float64)
        route=torch.stack(counts).mean(0) if counts else None
        if world>1:
            torch.distributed.all_reduce(stats); torch.distributed.all_reduce(duration,op=torch.distributed.ReduceOp.MAX); torch.distributed.all_reduce(peak,op=torch.distributed.ReduceOp.MAX)
            if route is not None: torch.distributed.all_reduce(route); route/=world
        if rank==0:
            log=dict(step=step+1,ce=stats[0].item()/world,aux=stats[2].item()/world,z_loss=stats[3].item()/world,tokens=int(stats[1].item()),tokens_per_sec=stats[1].item()/duration.item(),peak_mib=peak.item()/2**20,expert_fraction=None if route is None else route.cpu().tolist()); print(json.dumps(log),flush=True)
            with open(out/'train.jsonl','a') as f: f.write(json.dumps(log)+'\n')
        cumulative_tokens += int(stats[1].item())

        if rank == 0:
            writer.add_scalar('train/loss', log['ce'], step+1)
            writer.add_scalar('train/aux_loss', log['aux'], step+1)
            writer.add_scalar('train/z_loss', log['z_loss'], step+1)
            writer.add_scalar('train/lr', opt.param_groups[0]['lr'], step+1)
            writer.add_scalar('train/tokens', cumulative_tokens, step+1)
            writer.add_scalar('performance/tokens_per_sec', log['tokens_per_sec'], step+1)
            writer.add_scalar('performance/peak_mib', log['peak_mib'], step+1)

        if val_loader is not None and (
            (step+1) % a.eval_interval == 0
            or step+1 == a.steps
        ):
            val_loss, ppl = validate(
                model, val_loader, device, dtype, a.precision
            )

            result = {
                'step': step+1,
                'val_loss': val_loss,
                'ppl': ppl,
                'cumulative_tokens': cumulative_tokens
            }

            print(json.dumps(result), flush=True)

            with open(out/'val.jsonl', 'a') as f:
                f.write(json.dumps(result)+'\n')

            writer.add_scalar('val/loss', val_loss, step+1)
            writer.add_scalar('val/ppl', ppl, step+1)

            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    'config': asdict(c),
                    'model': model.state_dict()
                }, out/'best.pt')

        if rank == 0 and engine is None and a.save_interval > 0:
            if (step+1) % a.save_interval == 0:
                torch.save({
                    'config': asdict(c),
                    'model': model.state_dict(),
                    'step': step+1
                }, out/f'checkpoint_{step+1}.pt')

        if engine is None and rank == 0 and a.resume_interval > 0:
            if (
                (step+1) % a.resume_interval == 0
                or step+1 == end_step
            ):
                save_checkpoint(
                    out=out,
                    model=model,
                    optimizer=opt,
                    scheduler=sched,
                    scaler=scaler,
                    config=asdict(c),
                    args=a,
                    step=step+1,
                    epoch=epoch,
                    batch_cursor=batch_cursor,
                    epoch_generator_state=epoch_generator_state,
                    best_loss=best_loss,
                    cumulative_tokens=cumulative_tokens,
                    keep=a.keep_checkpoints
                )

    if writer is not None:
        writer.close()

    if rank==0: torch.save({'config':asdict(c),'model':model.state_dict()},out/'model.pt')
    if engine is not None: engine.save_checkpoint(str(out/'ds_checkpoint'))
if __name__=='__main__': main()

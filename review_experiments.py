"""Chapter 5 experiments. Run from the repository root with the thesis environment."""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from utilities.data_split import mobility_path
from utilities.normalization import normalize_inputs, denormalize_labels
from utilities.plot_style import use_thesis_style

OUT = Path("results/review")
VARIANTS = ("no_npi", "no_mobility", "no_mask", "daily", "embedding", "growth")


def contact_levels(days, rates, start=5, horizon=90):
    """Remaining contact fraction at integer days. A change replaces the previous level."""
    if (days[:, 1:] < days[:, :-1]).any() or (days != days.round()).any():
        raise ValueError("Expected ordered integer change days")
    t = torch.arange(start, start+horizon, device=days.device)
    index = (days[:, :, None] <= t).long().sum(1)
    levels = torch.cat((torch.ones_like(rates[:, :1]), 1-rates), dim=1)
    return levels.gather(1, index)


def configure(env, variant):
    from architectures.staeformer_concat_mobility_npi import STAEformer
    cfg = env["MODEL_CONFIG"]
    if variant == "no_npi":
        cfg["input_dim"] = env["N_FEATURES"]
        env["append_npi_features"] = lambda x, days, rates: x
    elif variant == "no_mobility":
        cfg["mobility_embedding_dim"] = 0
        env["get_mobility_batch"] = lambda idx: None
    elif variant == "no_mask":
        cfg["causal"] = False
    elif variant == "daily":
        cfg["input_dim"] = env["N_FEATURES"] + env["HORIZON"]

        def append(x, days, rates):
            levels = contact_levels(days, rates, env["T_IN"], env["HORIZON"])
            return torch.cat((x, levels[:, None, None].expand(*x.shape[:3], -1)), -1)
        env["append_npi_features"] = append
    elif variant == "embedding":
        from architectures.staeformer_npi_embedding import STAEformer
    elif variant != "growth":
        raise ValueError(variant)
    torch.manual_seed(env["TRAIN_SEED"])
    model = STAEformer(**cfg).to(env["device"])
    if variant == "embedding":
        idx = env["train_idx"]
        model.fit_npi_normalizer(env["damping_days"][idx], env["damping_rates"][idx])
    env["model"] = model


def growth_penalty(pred, target, stats):
    """MAE of national log E increments within the forecast, with a numerical floor."""
    def increments(z):
        log_e = denormalize_labels(z, stats)[..., 1::8]
        national = torch.expm1(log_e).sum(dim=(-1,-2))
        return torch.diff(torch.log(national.clamp_min(1e-6)), dim=1)
    return (increments(pred)-increments(target)).abs().mean()


def notebook(variant, train=False, smoke=False):
    """Reuse the actual training, checkpoint, split and data cells without writing the notebook."""
    cells = json.loads(Path("architectures_modified_STAEformer.ipynb").read_text())["cells"]
    code = {c["id"]: "".join(c["source"]) for c in cells if c["cell_type"] == "code"}
    env = {"__name__": "__main__"}
    for key in ("model-name", "settings", "load-data", "split", "normalize", "inputs",
                "loaders", "model", "training"):
        src = code[key]
        if key == "settings":
            for name, value in (("TRAIN", train), ("SMOKE_TEST", smoke)):
                marker = name+" = False\n"
                if src.count(marker) != 1:
                    raise RuntimeError("Unexpected notebook settings for "+name)
                src = src.replace(marker, f"{name} = {value}\n")
        if key == "training" and variant == "growth":
            # Keep validation, LR scheduling and early stopping on normalized MAE.
            marker = "loss = criterion(predictions, targets)"
            if src.count(marker) != 1:
                raise RuntimeError("Training objective changed")
            env["growth_penalty"] = growth_penalty
            src = src.replace(marker, marker+" + growth_penalty(predictions, targets, stats)")
        exec(compile(src, "notebook/"+key, "exec"), env)
        if key == "settings" and train and not smoke and Path(env["MODEL_PATH"]).exists():
            raise FileExistsError("Checkpoint exists. Use evaluate or archive the previous run first.")
        if key == "model-name" and variant != "full":
            env["MODEL_NAME"] = "review_"+variant
        if key == "model" and variant != "full":
            configure(env, variant)
    return env


def donors(group, rng):
    """A random cycle of groups preserves group sizes and excludes fixed points."""
    order = rng.permutation(np.unique(group))
    if len(order) < 2:
        raise ValueError("Two or more test groups required")
    result = np.empty(len(group), dtype=int)
    for a, b in zip(order, np.roll(order, 1)):
        result[group == a] = rng.permutation(np.flatnonzero(group == b))
    return result


@torch.inference_mode()
def predict(e, pos, plan=None, mobility=None, reference=None, remove=False):
    x, days, rates, group, _ = e["datasets"]["test"].tensors
    device = e["device"]
    donor = pos if plan is None else plan
    r = rates[donor].clone()
    if remove:
        r[:, 0] = 0
    z = e["append_npi_features"](x[pos].to(device), days[donor].to(device), r.to(device))
    w = (reference.to(device) if reference is not None else
         e["get_mobility_batch"](group[pos if mobility is None else mobility]))
    out = e["model"](z, w).cpu().numpy()
    return denormalize_labels(out, e["stats"]).astype(float)


def exposed(log):
    return np.expm1(log[..., 1::8].astype(float)).sum(axis=(-1, -2))


def scores(e, case, plan=None, mobility=None, reference=None):
    rows, curves = [], []
    ids = e["test_idx"]
    for i in range(0, len(ids), e["BATCH_SIZE"]):
        pos = np.arange(i, min(i+e["BATCH_SIZE"], len(ids)))
        pred = predict(e, pos, None if plan is None else plan[pos],
                       None if mobility is None else mobility[pos], reference)
        curves.extend(exposed(pred))
        for j, p in enumerate(pos):
            y = e["Y_test_log"][p].astype(float)
            norm = np.mean(np.abs(pred[j]-y)/e["stats"]["y_std"][0])
            actual = np.expm1(y)
            err = np.abs(np.expm1(pred[j])-actual)
            if not np.isfinite(err).all():
                raise ValueError("Non-finite model output")
            mask = actual > 0
            rows.append(dict(case=case, sample=ids[p], matrix=e["split"]["matrix_id_per_sample"][ids[p]],
                             plan_sample=ids[p if plan is None else plan[p]],
                             mobility_sample=-1 if reference is not None else ids[p if mobility is None else mobility[p]],
                             mae=err.mean(), mse=np.mean(err**2), normalized_mae=norm,
                             mape=100*np.mean(err[mask]/actual[mask]), count=mask.sum()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/f"{case}_samples.csv", index=False)
    summary = df[["mae", "mse", "normalized_mae"]].mean().to_dict()
    summary.update(case=case, mape=np.average(df.mape, weights=df["count"]),
                   parameters=sum(p.numel() for p in e["model"].parameters()),
                   epoch=e["best_epoch"])
    return summary, np.asarray(curves)


def response(e, curves, case):
    ids = e["test_idx"]
    history = exposed(e["X"][ids])
    true = np.c_[history, exposed(e["Y_test_log"])]
    pred = np.c_[history, curves]
    days = e["damping_days"][ids].numpy().astype(int)
    rates = e["damping_rates"][ids].numpy().astype(float)
    rows = []
    for i, ds in enumerate(days):
        for k, d in enumerate(ds):
            other = np.delete(ds, k)
            delta = rates[i,k] - (rates[i,k-1] if k else 0)
            if d < 8 or d+7 >= true.shape[1] or abs(delta)<.05 or ((other>=d-8)&(other<=d+7)).any():
                continue
            def change(z):
                if (z[i,d-8:d+8]<=0).any():
                    return np.nan
                a,b,c = np.log(z[i,[d-8,d-1,d+7]])
                return (c-b)/8-(b-a)/7
            rows.append([ids[i], k+1, d, delta, change(true), change(pred)])
    df = pd.DataFrame(rows, columns=["sample","event","day","delta","simulation","prediction"])
    df.to_csv(OUT/f"{case}_events.csv", index=False)
    valid = df.dropna()
    a,b = valid.simulation.to_numpy(), valid.prediction.to_numpy()
    big = np.abs(a)>1e-4
    fig,ax = plt.subplots(figsize=(4,4),layout="constrained")
    ax.scatter(a,b,s=10,alpha=.65)
    ax.axline((0,0),slope=1,ls=":",color="grey")
    ax.set(xlabel=r"Simulated $\Delta\psi_m$ (day$^{-1}$)", ylabel=r"Predicted $\Delta\psi_m$ (day$^{-1}$)")
    fig.savefig(OUT/f"{case}_response.pdf")
    plt.close(fig)
    return dict(events=len(a), excluded=len(df)-len(a),
                response_mae=np.mean(abs(a-b)) if len(a) else np.nan,
                slope=np.polyfit(a,b,1)[0] if len(a)>1 and np.ptp(a)>0 else np.nan,
                sign_accuracy=np.mean(np.sign(a[big])==np.sign(b[big])) if big.any() else np.nan)


def evaluate(e, case):
    summary, curves = scores(e, case)
    summary.update(response(e, curves, case))
    if case == "full":
        ids = e["test_idx"]
        days = e["damping_days"][ids].numpy()
        truth = exposed(e["Y_test_log"])
        t = np.arange(e["T_IN"],e["T_IN"]+e["HORIZON"])
        fig,axes = plt.subplots(2,2,figsize=(7,4),layout="constrained")
        for row,i in enumerate((1,min(15,len(ids)-1))):
            for z,label in ((truth[i],"MEmilio"),(curves[i],"Modified STAEformer")):
                axes[row,0].plot(t,z,label=label)
                axes[row,1].plot(t[:-1]+.5,np.diff(z))
            for ax in axes[row]:
                for d in days[i]:
                    if d-1>=t[0]:
                        ax.axvline(d-1,ls=":",color="grey",lw=.8)
                ax.set_xlabel("Simulation day")
            axes[row,0].set_ylabel(f"Sample {i+1} · $E$ (persons)")
            axes[row,1].set_ylabel(r"$\Delta E$ (persons/day)")
        axes[0,0].legend(fontsize=7)
        fig.savefig(OUT/"examples.pdf")
        plt.close(fig)
    pd.DataFrame([summary]).to_csv(OUT/f"model_{case}.csv", index=False)
    print(summary)


def swaps(e, repeats):
    from utilities.mobility_filter import filter_mobility
    reference = torch.log1p(torch.from_numpy(filter_mobility(np.loadtxt(e["MOBILITY_PATH"]))))
    groups = e["split"]["matrix_id_per_sample"][e["test_idx"]]
    rng = np.random.default_rng(42)
    rows = [scores(e,"original")[0], scores(e,"reference",reference=reference)[0]]
    for n in range(repeats):
        order = donors(groups, rng)
        rows.extend([scores(e,f"plan_{n}",plan=order)[0], scores(e,f"matrix_{n}",mobility=order)[0]])
    df = pd.DataFrame(rows)
    df["delta_mape_pp"] = df.mape-df.mape.iloc[0]
    df.to_csv(OUT/"swaps.csv", index=False)
    print(df)


def select_cases(days, groups, count, start, end):
    """Prefer one case per matrix. Require the complete post window and unchanged inputs."""
    valid = np.flatnonzero((days[:,0]>=start+1)&(days[:,0]+9<=end)&(days[:,0]<days[:,1]))
    rng = np.random.default_rng(42)
    valid = rng.permutation(valid)
    _, first = np.unique(groups[valid],return_index=True)
    order = np.r_[valid[np.sort(first)],np.delete(valid,first)]
    if len(order)<count:
        raise ValueError(f"Only {len(order)} eligible cases for {count} requested")
    return order[:count]


def simulate(e, idx, remove):
    import memilio.simulation as mio
    from memilio.surrogatemodel.GNN import data_generation as dg
    days = np.asarray(e["data"]["damping_day"][idx],float).tolist()
    rates = np.asarray(e["data"]["damping_coeff"][idx],float)[:,0,0].copy()
    if remove:
        days, rates = days[1:], rates[1:]
    initial = np.expm1(e["X"][idx,0].astype(float))
    path = mobility_path(e["MOBILITY_DIR"],idx,e["Q"])
    start = time.perf_counter()
    graph = dg.get_graph(6,str(Path("data").resolve()),path,mio.Date(2020,10,1),mio.Date(2021,10,31))
    result,_,_,solver = dg.run_secir_groups_simulation(
        e["T_IN"]+e["HORIZON"]-1,days,rates.tolist(),graph,False,6,initial_state=initial)
    values = np.asarray(result).transpose(1,0,2).copy()
    return values,solver,time.perf_counter()-start


def validate(actual, target, label):
    if actual.shape != target.shape or not np.isfinite(actual).all() or not np.allclose(
            actual,target,rtol=1e-4,atol=1e-3):
        raise ValueError(f"{label}: replay mismatch. Check tensor order, precision, dates, matrices and MEmilio build.")


def counterfactual(e,count,simulate_fn=simulate):
    ids = e["test_idx"]
    ds = np.asarray(e["data"]["damping_day"])[ids].astype(int)
    groups = e["split"]["matrix_id_per_sample"][ids]
    start = e["T_IN"]
    positions = select_cases(ds,groups,count,start,start+e["HORIZON"]-1)
    rows, times = [], []
    for pos in positions:
        idx = ids[pos]
        day = ds[pos,0]
        target = np.expm1(np.concatenate([e["X"][idx],e["Y_test_log"][pos]]).astype(float))
        base,solver,total = simulate_fn(e,idx,False)
        validate(base,target,f"sample {idx}")
        cf,solver2,total2 = simulate_fn(e,idx,True)
        validate(cf[:day],base[:day],f"pre-intervention sample {idx}")
        if not np.isfinite(cf).all() or cf.shape != base.shape:
            raise ValueError("Invalid scenario")
        times.append([idx,solver,total,solver2,total2,np.max(abs(base-target))])
        actual,alternative = [z[start:,:,1::8].sum((1,2)) for z in (base,cf)]
        fitted,changed = [exposed(predict(e,np.array([pos]),remove=r))[0] for r in (False,True)]
        for t,(a,b,c,d) in enumerate(zip(actual,alternative,fitted,changed),start):
            rows.append([idx,groups[pos],day,t,t-day+1,a,b,c,d,b-a,d-c,abs((d-c)-(b-a)),
                         100*(b-a)/a if a>0 else np.nan,100*(d-c)/c if c>0 else np.nan])
        print(f"Validated {len(times)}/{count}, sample {idx}",flush=True)
    df = pd.DataFrame(rows,columns="sample matrix d1 day offset E_base E_removed pred_base pred_removed effect predicted_effect absolute_error effect_pct predicted_pct".split())
    df.to_csv(OUT/"counterfactual_daily.csv",index=False)
    pd.DataFrame(times,columns="sample solver_s total_s solver_removed_s total_removed_s max_replay_error".split()).to_csv(OUT/"simulation_time.csv",index=False)
    after = df[df.offset.between(2,10)].groupby("sample")[["effect","predicted_effect","absolute_error"]].mean()
    after["bias"] = after.predicted_effect-after.effect
    after["same_sign"] = np.sign(after.effect)==np.sign(after.predicted_effect)
    after.to_csv(OUT/"counterfactual_post.csv")
    print(after.mean())
    fig,ax = plt.subplots(figsize=(6,3),layout="constrained")
    aligned = df[df.offset.between(-10,15)].groupby("offset")
    for col,name in [("effect","MEmilio"),("predicted_effect","Modified STAEformer")]:
        avg = aligned[col].mean()
        ax.plot(avg.index,avg,label=name)
    ax.axvline(0,ls=":",color="grey")
    ax.set(xlabel=r"Days since $d_1-1$",ylabel=r"$E_{\mathrm{removed}}-E_{\mathrm{base}}$ (persons)")
    ax.legend()
    fig.savefig(OUT/"counterfactual.pdf")
    plt.close(fig)


@torch.inference_mode()
def benchmark(e):
    rows = []
    ids = e["test_idx"]
    for dev in dict.fromkeys([e["device"],torch.device("cpu")]):
        model = e["model"].to(dev)
        hardware = torch.cuda.get_device_name(dev) if dev.type=="cuda" else platform.processor() or platform.machine()
        if dev.type=="cpu" and Path("/proc/cpuinfo").exists():
            hardware = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                             if l.startswith("model name")),hardware)
        def sync():
            if dev.type=="cuda":
                torch.cuda.synchronize(dev)
        for size in (1,10,100):
            if size>len(ids):
                continue
            idx = ids[:size]
            persons = np.expm1(e["X"][idx].astype(float))
            def inputs():
                x = torch.from_numpy(normalize_inputs(np.log1p(persons),e["stats"])).to(dev)
                z = e["append_npi_features"](x,e["damping_days"][idx].to(dev),e["damping_rates"][idx].to(dev))
                w = torch.log1p(e["W_unique"][e["mob_idx"][idx]]).float().to(dev)
                return z,w
            def pipeline():
                y = model(*inputs())
                return torch.expm1(denormalize_labels(y,e["stats"])).cpu()
            try:
                fixed = inputs()
                for kind,fn in [("forward",lambda:model(*fixed)),("pipeline",pipeline)]:
                    for _ in range(2):
                        fn()
                    samples = []
                    for _ in range(5):
                        sync()
                        t = time.perf_counter()
                        fn()
                        sync()
                        samples.append(time.perf_counter()-t)
                    elapsed = np.median(samples)
                    rows.append([hardware,torch.get_num_threads(),size,kind,elapsed,elapsed/size,size/elapsed])
                del fixed
            except torch.cuda.OutOfMemoryError:
                print("GPU memory insufficient for batch",size)
                torch.cuda.empty_cache()
    e["model"].to(e["device"])
    pd.DataFrame(rows,columns="hardware cpu_threads batch mode median_s seconds_per_sample samples_per_s".split()).to_csv(OUT/"runtime.csv",index=False)


def report():
    files = sorted(OUT.glob("model_*.csv"))
    if files:
        table = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        table.to_csv(OUT/"comparison.csv",index=False)
        table.to_latex(OUT/"comparison.tex",columns=["case","parameters","normalized_mae","mae","mape","slope","sign_accuracy"],
                       escape=True,index=False,float_format="%.4f")
        print(table.to_string(index=False))
    if OUT.name == "smoke":
        return
    points = []
    for n in (20,40,80,160):
        suffix = f"_matrices{n}" if n<160 else ""
        p = Path(f"results/training_staeformer_m_90days{suffix}.json")
        if p.exists():
            log = json.loads(p.read_text())
            h = log["history"]
            k = h["epoch"].index(log["best_epoch"])
            points.append([n*5,h["train_loss"][k],h["val_loss"][k]])
    if len(points)>1:
        df = pd.DataFrame(points,columns=["samples","training","validation"])
        df.to_csv(OUT/"learning_curve.csv",index=False)
        ax = df.plot(x="samples",marker="o",ylabel="Normalized MAE",xlabel="Training samples")
        ax.figure.savefig(OUT/"learning_curve.pdf",bbox_inches="tight")
        plt.close(ax.figure)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["swaps","counterfactual","runtime","train","evaluate","report","baseline"])
    parser.add_argument("variant",choices=VARIANTS,nargs="?")
    parser.add_argument("--count",type=int,default=20)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if (args.task in ("train","evaluate")) != bool(args.variant) or args.count<1 or args.repeats<1:
        parser.error("Choose a variant only for train/evaluate and positive counts")
    if args.smoke and args.task!="train":
        parser.error("--smoke requires train")
    use_thesis_style()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.smoke:
        OUT = OUT/"smoke"
        OUT.mkdir(exist_ok=True)
    if args.task!="report":
        env = notebook(args.variant or "full",args.task=="train",args.smoke)
        if args.task=="swaps":
            swaps(env,args.repeats)
        elif args.task=="counterfactual":
            counterfactual(env,args.count)
        elif args.task=="runtime":
            benchmark(env)
        else:
            evaluate(env,args.variant or "full")
    report()

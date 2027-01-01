"""Small integration test without thesis data, MEmilio or GPU."""
import json
import os
import pickle
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import review_experiments as rev


def test_review():
    torch.set_num_threads(1)
    original = Path.cwd()
    nb = (original/"architectures_modified_STAEformer.ipynb").read_text()
    with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available",return_value=False):
        try:
            os.chdir(tmp)
            Path("architectures_modified_STAEformer.ipynb").write_text(nb.replace("N_DISTRICTS = 400","N_DISTRICTS = 3").replace("HORIZON = 90","HORIZON = 30"))
            rev.OUT.mkdir(parents=True)
            data = Path("generated_data_mobility_3")
            data.mkdir()
            rng = np.random.default_rng(16)
            raw = dict(inputs=rng.random((100,5,3,48))+2, labels=rng.random((100,30,3,48))+2,
                       damping_day=np.tile([10,21,32],(100,1)),
                       damping_coeff=np.broadcast_to(rng.random((100,3,1,1))*.5,(100,3,6,6)))
            (data/"GNN_data_90days_3dampings_classic1k.pickle").write_bytes(pickle.dumps(raw))
            folder = Path("data/Germany/gen_mobility_new_dataset_3")
            folder.mkdir(parents=True)
            for i in range(0,100,5):
                np.savetxt(folder/f"mobility_nr_{i}.txt",rng.random((3,3)))
            (folder.parent/"mobility").mkdir()
            np.savetxt(folder.parent/"mobility/commuter_mobility.txt",np.ones((3,3)))
            with patch("utilities.mobility_filter.working_population",return_value=np.ones(3)):
                for name in (*rev.VARIANTS,"full"):
                    env = rev.notebook(name,True,True)
                    rev.evaluate(env,name)
                rev.swaps(env,1)
                rev.benchmark(env)
                rev.report()
                def fake(e,i,remove):
                    y = np.expm1(np.concatenate([raw["inputs"][i],raw["labels"][i]]))
                    if remove:
                        y[10:,:,1::8]+=1
                    return y,1.,2.
                rev.counterfactual(env,2,fake)
                assert np.allclose(pd.read_csv(rev.OUT/"counterfactual_post.csv").effect,18)
                assert len(pd.read_csv(rev.OUT/"comparison.csv"))==1+len(rev.VARIANTS)
                frame = pd.read_csv(rev.OUT/"matrix_0_samples.csv")
                assert (frame["matrix"]!=frame.mobility_sample//5).all()
                levels = rev.contact_levels(torch.tensor([[3,6,8]]),torch.tensor([[.2,.4,.1]]),5,4)
                torch.testing.assert_close(levels,torch.tensor([[.8,.6,.6,.9]]))
                try:
                    rev.validate(np.ones(3),np.zeros(3),"test")
                except ValueError:
                    pass
                else:
                    raise AssertionError("Mismatched control was accepted")
        finally:
            os.chdir(original)


if __name__=="__main__":
    test_review()
    print("OK")

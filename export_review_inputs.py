"""Optional local archive of the original mobility matrices, NPI schedules and split."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import io
import numpy as np
from utilities.data_split import load_dataset, split_by_mobility, mobility_path


def export():
    data = load_dataset("generated_data_mobility_3/GNN_data_90days_3dampings_classic1k.pickle")
    split = split_by_mobility(len(data["inputs"]),q=5,seed=42)
    folder = "data/Germany/gen_mobility_new_dataset_3"
    files = [Path(mobility_path(folder,int(m)*5)) for m in np.unique(split["matrix_id_per_sample"])]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)
    out = Path("results/review/inputs.zip")
    out.parent.mkdir(parents=True,exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf,damping_day=data["damping_day"],damping_coeff=data["damping_coeff"],**split)
    with ZipFile(out,"x",compression=ZIP_DEFLATED) as z:
        z.writestr("plans_and_split.npz",buf.getvalue())
        for f in files:
            z.write(f,"matrices/"+f.name)
    print(out)


if __name__=="__main__":
    export()

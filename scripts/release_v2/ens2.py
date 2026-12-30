"""v2 (2026-12-19): in-memory ensemble of fold-5 models on their validation cases (the 21 gold parts).
For each case: the preprocessed data (same data folder for all models), each model's sliding-window logits ->
probabilities at the original shape (nnU-Net's own convert_predicted_logits_to_segmentation_with_correct_shape),
averaged, argmax, written with the dataset's reader/writer. Nothing but the final segmentation is written (the
--npz route wrote 34 GB per model and filled the quota on 2026-12-18).
python ens2.py OUT_DIR PREPROCESSED_DATA_DIR SPLITS_JSON FOLD MODEL_DIR [MODEL_DIR ...]   (CASES env: subset)"""
import os, sys, time
import numpy as np, torch, blosc2
from batchgenerators.utilities.file_and_folder_operations import load_pickle, load_json, join, maybe_mkdir_p
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
import inspect, nnunetv2


def patch_trainer(model_dir):
    """nnU-Net master's predictor calls build_network_architecture(name, kwargs, req_import, n_in, n_out, ...) but the
    pretrained trainers also need input_patch_size: give their class a wrapper that passes the plans' patch size."""
    tr_name = os.path.basename(model_dir.rstrip("/")).split("__")[0]
    cls = recursive_find_trainer_class_by_name(tr_name)
    orig = cls.build_network_architecture
    sig = inspect.signature(orig)
    if "input_patch_size" not in sig.parameters or getattr(orig, "_ens2", False):
        return
    patch = tuple(load_json(join(model_dir, "plans.json"))["configurations"]["3d_fullres"]["patch_size"])

    def wrapped(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import, num_input_channels,
                num_output_channels, enable_deep_supervision=True, **kw):
        return orig(architecture_class_name=architecture_class_name, arch_init_kwargs=arch_init_kwargs,
                    arch_init_kwargs_req_import=arch_init_kwargs_req_import, input_patch_size=patch,
                    num_input_channels=num_input_channels, num_output_channels=num_output_channels,
                    enable_deep_supervision=enable_deep_supervision, **kw)
    wrapped._ens2 = True
    setattr(cls, "build_network_architecture", staticmethod(wrapped))
    print("patched", tr_name, "patch", patch, flush=True)

out, pre, splits, fold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
models = sys.argv[5:]
maybe_mkdir_p(out)
val = sorted(load_json(splits)[fold]["val"])
if os.environ.get("CASES"):
    val = [k for k in val if k in os.environ["CASES"].split()]
preds = []
for m in models:
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                        device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    patch_trainer(m)
    p.initialize_from_trained_model_folder(m, use_folds=(fold,), checkpoint_name="checkpoint_final.safetensors")
    preds.append(p)
    print("loaded", m, "mirroring", p.allowed_mirroring_axes, flush=True)
dj = preds[0].dataset_json
rw = preds[0].plans_manager.image_reader_writer_class()
for k in val:
    f = join(out, k + dj["file_ending"])
    if os.path.exists(f):
        print("have", k); continue
    t = time.time()
    data = torch.from_numpy(blosc2.open(urlpath=join(pre, k + ".b2nd"), mode="r")[:])
    props = load_pickle(join(pre, k + ".pkl"))
    acc = None
    for p in preds:
        lg = p.predict_sliding_window_return_logits(data).cpu()
        _, pr = convert_predicted_logits_to_segmentation_with_correct_shape(
            lg, p.plans_manager, p.configuration_manager, p.label_manager, props, return_probabilities=True)
        del lg
        pr = pr.astype(np.float32)
        acc = pr if acc is None else acc + pr
        del pr
    assert acc.shape[0] == len(preds[0].label_manager.all_labels) - (preds[0].label_manager.has_ignore_label), acc.shape
    seg = np.argmax(acc, 0).astype(np.uint8)
    del acc
    rw.write_seg(seg, f, props)
    print(k, data.shape, f"{time.time() - t:.0f}s", flush=True)
print("done")

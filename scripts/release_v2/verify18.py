import sys, numpy as np, blosc2, pickle, nibabel as nib
P="/home/morgaoli/wood-defect-seg/data/nnUNet_preprocessed"; F="Spacing__0.65_0.40_0.65___Norm__Z"
for c in sys.argv[1:]:
    a=blosc2.open(f"{P}/Dataset016_WoodFinal/{F}/{c}_seg.b2nd",mode="r")[:]; b=blosc2.open(f"{P}/Dataset018_WoodR12/{F}/{c}_seg.b2nd",mode="r")[:]
    d16=blosc2.open(f"{P}/Dataset016_WoodFinal/{F}/{c}.b2nd",mode="r").shape; d18=blosc2.open(f"{P}/Dataset018_WoodR12/{F}/{c}.b2nd",mode="r").shape
    lab=np.asarray(nib.load(f"/home/morgaoli/wood-defect-seg/data/nnUNet_raw/Dataset018_WoodR12/labelsTr/{c}.nii.gz").dataobj)
    p16=pickle.load(open(f"{P}/Dataset016_WoodFinal/{F}/{c}.pkl","rb")); p18=pickle.load(open(f"{P}/Dataset018_WoodR12/{F}/{c}.pkl","rb"))
    print(c,"seg",a.shape,b.shape,a.dtype,b.dtype,"data",d16,d18,"diff vox",int((a!=b).sum()),
          "classes18",np.unique(b,return_counts=True),"raw label counts",np.bincount(lab.ravel(),minlength=8)[:8],
          "props same keys",sorted(p16)==sorted(p18),"bbox same",p16.get("bbox_used_for_cropping")==p18.get("bbox_used_for_cropping"))

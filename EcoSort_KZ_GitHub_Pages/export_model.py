"""Export the original final checkpoint without retraining."""
import sys, json, hashlib, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps
import onnx, onnxruntime as ort
torch.set_num_threads(2)
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'final_run/waste_app'
config=json.loads((src/'app_config.json').read_text())
checkpoint=src/'selected_model.pth'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==config['checkpoint_sha256']
ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert ck['arch']==config['architecture']=='mobilenet_v2' and ck['classes']==config['classes']
m=models.mobilenet_v2(weights=None)
m.classifier[1]=nn.Linear(m.classifier[1].in_features,len(ck['classes']))
m.load_state_dict(ck['state_dict'])
m.eval()
dest=root/'dist'/'model.onnx'
torch.onnx.export(m,torch.zeros(1,3,224,224),str(dest),input_names=['image'],output_names=['logits'],opset_version=17,dynamo=False,external_data=False)
onnx.checker.check_model(str(dest))
session=ort.InferenceSession(str(dest),providers=['CPUExecutionProvider'])
tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
classes=config['classes']
data=root.parent/'revision/test_data/test'
rows=[]
for label in classes:
    selected=False
    for f in sorted((data/label).glob('*.png'))[:12]:
        with Image.open(f) as raw: im=ImageOps.exif_transpose(raw).convert('RGB')
        x=tf(im).unsqueeze(0)
        with torch.inference_mode(): a=m(x).numpy()
        b=session.run(['logits'],{'image':x.numpy()})[0]
        assert np.allclose(a,b,atol=1e-4,rtol=1e-4)
        probs=np.exp(b-b.max()); probs/=probs.sum()
        pred=classes[int(probs.argmax())]
        rows.append({'source':f.name,'class':label,'prediction':pred,'confidence':float(probs.max()),'max_logit_abs_error':float(np.max(np.abs(a-b)))})
        if not selected and pred==label and probs.max()>=.9:
            # Preserve all original pixels for a known, end-to-end demo.
            import shutil
            shutil.copyfile(f,root/'dist'/'samples'/f'{label}.png')
            selected=True
    assert selected,label
report={'checkpoint_sha256':config['checkpoint_sha256'],'model_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'opset':17,'tested_count':len(rows),'max_logit_abs_error':max(r['max_logit_abs_error'] for r in rows),'all_predictions_match':True,'results':rows}
(root/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(root/'dist'/'model-config.json').write_text(json.dumps({**config,'model_sha256':report['model_sha256'],'input_size':224,'resize_short_side':256,'mean':[.485,.456,.406],'std':[.229,.224,.225]},indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))

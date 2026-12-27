"""Streamlit: бір нақты experiment-тен алынған үздік модельді жүктеу."""
from pathlib import Path
import json, hashlib
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Қалдықтарды жіктеу",page_icon="♻️")
st.title("Қалдықтарды сурет бойынша жіктеу")
st.caption("Қалдықты төрт материал санатының біріне жіктеу прототипі.")
label={"glass":"Шыны","metal":"Металл","paper":"Қағаз","plastic":"Пластик"}
transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),
                             transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

@st.cache_resource
def load_model():
    cfg=json.loads((ROOT/"app_config.json").read_text(encoding="utf-8"))
    path=ROOT/"selected_model.pth"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg["checkpoint_sha256"]:
        raise ValueError("Модель файлы таңдалған экспериментпен сәйкес келмейді.")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["arch"]!=cfg["architecture"] or ck["classes"]!=cfg["classes"]:
        raise ValueError("Модель метадеректері сәйкес емес.")
    classes=ck["classes"]
    if ck["arch"]=="resnet18":
        model=models.resnet18(weights=None); model.fc=nn.Linear(model.fc.in_features,len(classes))
    elif ck["arch"]=="mobilenet_v2":
        model=models.mobilenet_v2(weights=None);model.classifier[1]=nn.Linear(model.classifier[1].in_features,len(classes))
    else: raise ValueError("Белгісіз архитектура.")
    model.load_state_dict(ck["state_dict"]);model.eval()
    return model,classes,cfg

try:
    model,classes,cfg=load_model()
except (OSError,ValueError,RuntimeError,KeyError) as exc:
    st.error(f"Модельді жүктеу қатесі: {exc}");st.stop()

threshold=float(cfg["threshold"])
st.sidebar.write(f"Модель: **{cfg['architecture']}**")
st.sidebar.write(f"Validation бойынша таңдалған шек: **{threshold:.0%}**")
st.sidebar.caption("Шек финалдық эксперименттен алынды және test бойынша өзгертілмейді.")
mode=st.radio("Сурет көзі",["Сурет жүктеу","Камера"],horizontal=True)
file=(st.file_uploader("Қалдық суреті",type=["jpg","jpeg","png","webp","jfif"]) if mode=="Сурет жүктеу"
      else st.camera_input("Қалдықты кадр ортасына орналастырыңыз"))
if file is not None:
    try:
        with Image.open(file) as raw: img=ImageOps.exif_transpose(raw).convert("RGB")
        st.image(img,caption="Енгізілген сурет",width="stretch")
        with torch.inference_mode(): probs=torch.softmax(model(transform(img).unsqueeze(0)),1)[0].numpy()
        i=int(probs.argmax()); conf=float(probs[i])
        if conf>=threshold: st.success(f"Нәтиже: {label[classes[i]]} ({conf:.1%})")
        else: st.warning(f"Анықталмады. Ең ықтимал класс: {label[classes[i]]} ({conf:.1%}).")
        st.subheader("Кластар бойынша softmax бағалары")
        for j in probs.argsort()[::-1]: st.progress(float(probs[j]),text=f"{label[classes[j]]}: {probs[j]:.1%}")
    except (UnidentifiedImageError,OSError,ValueError) as exc:
        st.error(f"Суретті оқу мүмкін болмады: {exc}")
st.info("Бұл прототип тек төрт класты біледі. Softmax бағасы нақты ықтималдық ретінде калибрленбеген; жоғары сенімділік дұрыс нәтиженің кепілі емес.")

# ♻️ EcoSort KZ — Тұрмыстық қалдықтарды сурет бойынша жіктеу

**Computer Vision 1 | Data Science | DS-23A | Астана халықаралық университеті**

EcoSort KZ — тұрмыстық қалдықтардың суретін төрт материал санатының біріне жіктейтін компьютерлік көру жүйесі: **шыны, металл, қағаз (картонды қоса алғанда) және пластик**. Жоба екі CNN архитектурасын бірдей деректер бөлінісінде салыстырады және таңдалған модельді компьютер мен смартфонға арналған интерфейстерде қолданады.

- **Орындағандар:** Тілектес Жанерке, Әнуар Айжұлдыз
- **Тексерген:** Жолшиева Л. З.
- **Оқу жылы:** 2026

## Жобаның мақсаты

Қалдықтарды материал түріне қарай автоматты жіктеу мүмкіндігін зерттеу, екі нейрондық желінің нәтижелерін салыстыру және қолданушыға қазақ тіліндегі жұмыс істейтін прототип ұсыну.

## Демонстрация

- [EcoSort KZ — мобильді веб-қосымша (GitHub Pages)](https://zhanerke14.github.io/ecosort-kz/)
- [Мобильді нұсқаның жария репозиторийі](https://github.com/zhanerke14/ecosort-kz)
- [Google Colab — оқыту ноутбугі](https://colab.research.google.com/drive/1Yn_eaKTDU0tWe3cXfRae1YvhOOQp8-Lr?usp=sharing)
- [Жоба есебі (PDF)](report/%D0%96%D0%BE%D0%B1%D0%B0%20%D0%B5%D1%81%D0%B5%D0%B1%D1%96.docx.pdf)

> Мобильді нұсқа — Safari арқылы iPhone басты экранына қосуға болатын PWA. Бұл App Store арқылы таратылатын нативті iOS қолданбасы емес.

## Деректер және алдын ала өңдеу

Негізгі дереккөзі — Gary Thung және Mindy Yang әзірлеген [TrashNet](https://github.com/garythung/trashnet). 2 527 бастапқы суреттен төрт класс бойынша 2 384 кескін қалдырылды. Картон қағазға біріктірілді, trash класы негізгі оқытудан шығарылды. Бірдей RGB пиксельдер SHA-256 бойынша тексерілді; қайшы белгісі бар 6 файл алынып тасталды. Train/validation/test бөлінісі stratified split (seed = 42) арқылы жасалды.

| Жиынтық | Шыны | Металл | Қағаз | Пластик | Барлығы |
|---|---:|---:|---:|---:|---:|
| Train | 348 | 286 | 698 | 336 | 1 668 |
| Validation | 75 | 61 | 150 | 72 | 358 |
| Test | 75 | 62 | 149 | 72 | 358 |
| Real test | 6 | 5 | 10 | 5 | 26 |

Бұдан бөлек, негізгі төрт класқа жатпайтын 4 OOD суреті тексерілді. Сыртқы тест үшін әртүрлі интернет-сайттардан жиналған суреттер оқытуға қосылған жоқ. Олардың жеке URL мекенжайлары мен пайдалану құқықтары расталмағандықтан, бұл толық репозиторий оқу мақсатына арналған **жабық (Private)** нұсқа болып табылады.

## Әдістер

- ImageNet салмақтары бар **ResNet18** және **MobileNetV2**.
- Transfer Learning: 3 эпоха классификаторды оқыту + 7 эпоха fine-tuning.
- RGB, 224 × 224 кіріс, ImageNet нормализациясы; train үшін crop, flip, rotation, color jitter.
- Adam, batch size 32; Weighted CrossEntropyLoss салмақтары тек train жиынтығынан есептелді.
- Үздік checkpoint validation accuracy бойынша таңдалды, тең жағдайда macro F1 қолданылды.
- Accuracy, macro Precision, macro Recall, macro F1 және confusion matrix арқылы бағалау жүргізілді.

## Эксперимент нәтижелері

| Модель | Validation accuracy | Test accuracy | Test macro F1 | Real accuracy | Real macro F1 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 90,50% | 92,74% | 0,9169 | 80,77% | 0,7179 |
| **MobileNetV2** | **93,02%** | **93,02%** | **0,9183** | **88,46%** | **0,8654** |

MobileNetV2 validation нәтижесі жоғары және checkpoint көлемі кіші болғандықтан таңдалды (шамамен 9,15 МБ, ResNet18 — 44,79 МБ). Test-тегі айырма небәрі бір кескін: 333/358 және 332/358. Inference жылдамдығы жеке өлшенген жоқ.

![Оқыту қисықтары](FINAL_project_outputs/training_curves.png)

![Қателер матрицалары](FINAL_project_outputs/confusion_matrices.png)

### Сенімділік шегі

Validation жиынтығында кемінде 85% coverage шартымен 0,75 softmax шегі таңдалды. Шек test немесе real нәтижелеріне қарап өзгертілген жоқ.

| Жиынтық | Қабылданған суреттер | Coverage | Accepted accuracy |
|---|---:|---:|---:|
| Validation | 315/358 | 87,99% | 96,51% |
| Test | 312/358 | 87,15% | 98,40% (307/312) |
| Real | 23/26 | 88,46% | 91,30% (21/23) |

**98,40% — барлық test суреттеріндегі accuracy емес**, тек қабылданған болжамдардың дәлдігі. Төрт OOD суретінің үшеуі қабылданбады; жүйе белгісіз объектілерді мінсіз анықтамайды. Softmax бағасы калибрленген ықтималдық емес.

## Репозиторий құрылымы

```text
EcoSort-KZ-Computer-Vision/
├── README.md
├── Tilektes_Zh,_Anuar_A.ipynb        # Толық Colab ноутбугі
├── data/
│   ├── trashnet_raw.zip
│   └── real_test.zip
├── report/                         # Word және PDF есебі
├── FINAL_project_outputs/
│   ├── models/                     # Екі модель, оқыту тарихы
│   ├── waste_app/                  # Streamlit, конфигурация, checkpoint
│   ├── metrics.csv
│   ├── evaluation.json
│   ├── split_manifest.csv
│   ├── predictions.csv
│   ├── training_curves.png
│   └── confusion_matrices.png
└── EcoSort_KZ_GitHub_Pages/          # PWA, ONNX, JS, HTML, WASM
```

## Іске қосу

### 1. Google Colab — модельдерді оқыту

1. `Tilektes_Zh,_Anuar_A.ipynb` файлын Google Colab-та ашыңыз.
2. Runtime → Change runtime type → GPU (мысалы, T4) таңдаңыз.
3. Ұяшықтарды ретімен орындаңыз. Сұралғанда `data/` ішіндегі `trashnet_raw.zip` және `real_test.zip` файлдарын жүктеңіз.
4. Ноутбук жаңа эксперимент папкасына нәтижелерді, checkpoint-терді және Streamlit қосымшасын сақтайды; соңында `FINAL_project_outputs.zip` архивін жүктеуге болады.

Дайын checkpoint-ті пайдалану үшін модельдерді қайта оқыту қажет емес.

### 2. Streamlit — жергілікті веб-интерфейс (Windows)

PowerShell немесе CMD ашып, репозиторийдің түбірінен орындаңыз:

```powershell
cd FINAL_project_outputs/waste_app
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Терминалда берілген жергілікті URL мекенжайын ашыңыз (әдетте http://localhost:8501). Суретті жүктеңіз немесе камерамен түсіріңіз. `selected_model.pth` және `app_config.json` файлдарын өзгертпеңіз — олар бір финалдық экспериментке тиесілі.

### 3. EcoSort KZ — мобильді веб-интерфейс

[EcoSort KZ](https://zhanerke14.github.io/ecosort-kz/) сайтын iPhone-дағы Safari-де ашыңыз. Бөлісу → «На экран Домой» арқылы белгіше қосыңыз; камера немесе галерея арқылы суретті таңдаңыз.

Жергілікті сынау:

```powershell
cd EcoSort_KZ_GitHub_Pages
py -m http.server 8502
```

Браузерде http://localhost:8502 ашыңыз. MobileNetV2 қайта оқытусыз ONNX opset 17 форматына экспортталған. `verification.json` дерегі бойынша 48 бірдей алдын ала өңделген тензорда PyTorch және ONNX болжамдары сәйкес келді; бұл жаңа accuracy тесті емес.

## Шектеулер

- Сыртқы test жиынтығы шағын әрі дереккөздері толық расталмаған.
- Жүйе тек төрт материалды анықтайды, object detection немесе сегментация жасамайды.
- Жоғары softmax бағасы дұрыс жіктелудің кепілдігі емес.
- Пиксельдік дәл қайталанулар тексерілгенімен, өзгертілген ұқсас суреттерге толық кепілдік берілмейді.
- Бұл оқу прототипі, нақты өндірістік сұрыптау шешімін адам тексеруі керек.

## Топ мүшелерінің үлесі

- **Тілектес Жанерке:** сыртқы кескіндерді жинау, модельдерді оқыту, validation бойынша модель мен шекті таңдау, Streamlit және iPhone-да сынау.
- **Әнуар Айжұлдыз:** деректерді құрылымдау, алдын ала өңдеу, класс метрикалары мен қателер матрицаларын талдау, есеп материалдарын дайындау.
- **Бірге:** жобаның мақсатын анықтау, нәтижелерді талқылау және қорғауға дайындық.

## Дереккөздер

- [TrashNet — Gary Thung, Mindy Yang](https://github.com/garythung/trashnet)
- [Deep Residual Learning for Image Recognition (ResNet)](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)
- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf)
- [PyTorch](https://pytorch.org/) · [Streamlit](https://docs.streamlit.io/) · [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)

---

## English summary

**EcoSort KZ** is a four-class household waste image classification project developed for Computer Vision 1 at Astana International University. ResNet18 and MobileNetV2 were compared using the same stratified train/validation/test split. MobileNetV2 was selected based on validation accuracy and its compact checkpoint; it achieved 93.02% on the TrashNet test set (333/358), with macro F1 of 0.9183, and 88.46% on the small external test (23/26). The final classifier is available in a Streamlit interface and a browser-based ONNX PWA. This private academic repository includes the completed report, original training notebook, data archives, trained models, metrics, and demonstration source files. Third-party imagery is not relicensed by this repository.

## Лицензия және деректер көздері

- Жобаның авторлық бағдарламалық коды — MIT License.
- TrashNet деректер жиынтығы — MIT License.
- Деректер жиынтығының авторлары: Gary Thung, Mindy Yang (2016).
- Дереккөз: https://github.com/garythung/trashnet
- Сыртқы фотосуреттерге жобаның MIT лицензиясы қолданылмайды. Оларды тарату құқықтары расталмаған.

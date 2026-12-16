<div align="center">

# 🧠 Emotion Intelligence System

### Reading the feeling between the lines — one sentence at a time

An end-to-end deep learning project that detects **six emotions** in text using an **Attention BiLSTM**, served through a polished **Streamlit** web app.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-8B5CF6?style=for-the-badge)

**Built by Vinay Mehta**

</div>

![Emotion Intelligence System preview](assets/preview-analyze.jpg)

---

## ✨ What it does

Type any sentence and the app predicts which emotion it carries, with a confidence score and a full probability breakdown across all six emotions:

| 😢 Sadness | 😄 Joy | 💖 Love | 😠 Anger | 😨 Fear | 😲 Surprise |
|:---:|:---:|:---:|:---:|:---:|:---:|

**Highlights**

- 🎯 **90.7% validation accuracy** and **88.1% macro F1** on the `dair-ai/emotion` dataset
- ⚡ **Attention BiLSTM** built from scratch in TensorFlow / Keras (custom attention layer included)
- ⚖️ **Balanced class weights** so rare emotions like *surprise* are not ignored
- 🎨 **Modern dark UI** with a single-sentence analyzer, probability bars and friendly explanations
- 📁 **Batch analysis** — upload a CSV with a `text` column and download predictions
- 🧪 **Clean, humanized notebook** walking through the data, experiments, evaluation and model saving
- 🤗 **Deploy-ready** — trained model, metrics and requirements are already included

---

## 📊 Model performance

The shipped model (`models/emotion_attention_bilstm.keras`, 4.08 MB, 337,095 parameters) was trained with early stopping and reaches:

| Metric | Score |
|:---|---:|
| Validation accuracy | **90.70%** |
| Validation macro F1 | **88.13%** |
| Test accuracy (unseen data) | **90.20%** |
| Test macro F1 | **85.91%** |

**Per-class results on the validation set**

| Emotion | Precision | Recall | F1-score |
|:---|---:|---:|---:|
| 😢 Sadness | 0.962 | 0.915 | 0.938 |
| 😄 Joy | 0.959 | 0.902 | 0.930 |
| 💖 Love | 0.786 | 0.949 | 0.860 |
| 😠 Anger | 0.885 | 0.920 | 0.902 |
| 😨 Fear | 0.871 | 0.830 | 0.850 |
| 😲 Surprise | 0.696 | 0.963 | 0.808 |

> Class weights pushed *surprise* recall up to **96.3%**, which is exactly what I was aiming for.

---

## 🛠️ The model journey

I trained five models and picked the one that handled the rare emotions best:

| Model | Validation accuracy | What I learned |
|:---|:---:|:---|
| Baseline ANN (Flatten) | 82.8% | Learned fast, then memorised the training set. |
| Light ANN (GlobalAveragePooling) | 85.1% | Simpler and steadier, but blind to word order. |
| BiLSTM | 90.1% | Sequence order finally clicked. Big jump. |
| BiLSTM + class weights | 90.2% | Rare emotions got a fairer chance. |
| **Attention BiLSTM + class weights** | **90.7%** | **Best of the bunch — focuses on the words that matter. Final pick.** |

**Why attention?** Not every word matters equally. Attention lets the model weigh each hidden state, so emotional words like *beloved*, *helpless* or *furious* pull the prediction in the right direction.

### Architecture

```mermaid
flowchart LR
    A["📝 Raw text"] --> B["🔤 TextVectorization<br/>10,000 tokens · padded to 48"]
    B --> C["🧩 Embedding<br/>32 dimensions"]
    C --> D["🔁 Bidirectional LSTM<br/>32 units · return sequences"]
    D --> E["🎯 Attention layer<br/>custom Keras layer"]
    E --> F["📊 Dense + Softmax<br/>6 emotions"]
```

The `TextVectorization` layer and the custom `AttentionLayer` are **inside the saved model**, so the app can feed raw strings straight in.

---

## 📚 Dataset

[`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) — short, informal English texts (tweets, diary-style snippets) labelled with one of six emotions.

- **16,000** training rows · **2,000** validation rows · **2,000** test rows
- Labels: `0 = sadness`, `1 = joy`, `2 = love`, `3 = anger`, `4 = fear`, `5 = surprise`
- The classes are imbalanced (joy and sadness dominate), which is why the notebook tracks **macro F1** and uses **balanced class weights**.

---

## 📂 Project structure

```text
emotion-intelligence-system/
├── app.py                              # Streamlit web app (single + batch analysis)
├── Emotion_Intelligence_System.ipynb   # Clean notebook: EDA → training → evaluation → save
├── models/
│   ├── emotion_attention_bilstm.keras  # Trained Attention BiLSTM (ready to use)
│   └── metrics.json                    # Validation / test metrics shown in the app
├── assets/
│   ├── preview-analyze.jpg             # App screenshot (Analyze tab)
│   └── preview-about.jpg               # App screenshot (About tab)
├── .streamlit/
│   └── config.toml                     # Dark theme + config
├── requirements.txt                    # Dependencies for the app / deployment
├── requirements-notebook.txt           # Extra packages for re-running the notebook
├── .gitignore
├── LICENSE                             # MIT
└── README.md
```

---

## 🚀 Run it locally

```bash
# 1. Clone your repo (or download this folder)
git clone https://github.com/vinaymeht21-ctrl/emotion-intelligence-system.git
cd emotion-intelligence-system

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The app opens at **http://localhost:8501**. The trained model is already in `models/`, so no training is needed just to use the app.

---

## ☁️ Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repository** (make sure `app.py`, `requirements.txt` and the `models/` folder are included).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `vinaymeht21-ctrl/emotion-intelligence-system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Open **Advanced settings** and choose **Python 3.12** (or 3.13). `tensorflow-cpu==2.22.0` supports Python 3.10–3.14, and Streamlit needs 3.11+.
6. Click **Deploy!** The first build installs TensorFlow and takes a couple of minutes.

> 🔗 After deployment, paste your live URL here:
> **Live demo:** https://emotion-intelligence-system.streamlit.app/

<details>
<summary><b>Other deployment options</b></summary>

- **Hugging Face Spaces (Streamlit SDK):** create a Space, choose Streamlit, upload the same files.
- **Render / Railway / Docker:** run `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` and install `requirements.txt`.

</details>

---

## 🥾 Retrain from scratch (optional)

The notebook is clean (no saved outputs) and reproducible. Run it from the project root so the model lands in `models/`:

```bash
pip install -r requirements-notebook.txt
jupyter notebook Emotion_Intelligence_System.ipynb
```

It downloads the dataset, trains the models, evaluates on validation and test sets, and overwrites:

- `models/emotion_attention_bilstm.keras`
- `models/metrics.json` (the sidebar reads accuracy and F1 from here, so the UI updates automatically)

> Training took about **1 minute on CPU** for the final Attention BiLSTM (8–9 epochs with early stopping).

---

## 🖼️ More screenshots

| About the model | Batch analysis |
|:---:|:---:|
| ![About tab](assets/preview-about.jpg) | Upload a CSV with a `text` column, get predictions and download them. |

---

## ⚠️ Honest limitations

- **Sarcasm and irony** are still hard. "Great, another Monday" may read as joy.
- **Mixed emotions** get squeezed into a single label.
- **Very short texts** ("ok") carry little signal.
- The training labels themselves are noisy — some examples are ambiguous even to humans.

Emotions are messy. Treat the output as a hint, not a verdict. 🙂

## 🧭 What's next

- Fine-tune a small transformer (DistilBERT) and compare.
- Move to multi-label prediction so mixed emotions can coexist.
- Visualise attention weights so users can see which words fired.
- Add explanations and a feedback loop to collect real-world examples.

---

## 👋 About the author

**Vinay Mehta** — I built this project to explore how far a compact sequence model can go on real, messy emotion data. It started as a notebook experiment and ended with a small model and a web app I'm happy to share.

If you found this useful or fun, feel free to ⭐ the repo, fork it, or try your own sentences in the app.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

<div align="center">

Built with 🖤 by **Vinay Mehta** · TensorFlow · Keras · Streamlit · dair-ai/emotion

</div>

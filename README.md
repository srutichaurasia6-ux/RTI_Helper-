# 🇮🇳 RTI Helper – AI-Powered RTI Act Assistant

An AI-powered chatbot designed to help users understand India's **Right to Information (RTI) Act, 2005** through intelligent document retrieval and conversational question answering.

Built using Python, Streamlit, Google's Gemini API and Retrieval-Augmented Generation (RAG), RTI Helper retrieves relevant information from RTI documents and generates context-aware responses.

---

## 📌 About the Project

Understanding legal documents can be difficult, especially for people unfamiliar with legal terminology.

RTI Helper aims to make information about India's RTI Act more accessible by allowing users to ask questions in natural language and receive answers based on relevant legal documents.

Instead of relying entirely on the language model's internal knowledge, the chatbot uses a RAG pipeline to retrieve relevant document passages before generating responses.

## ✨ Features

- **AI-Powered Chatbot:** Ask questions about India's RTI Act using natural language.
- **Retrieval-Augmented Generation (RAG):** Generates answers using retrieved document information.
- **BM25 Keyword Search:** Finds relevant passages through keyword-based retrieval.
- **Semantic Embeddings:** Uses Gemini embeddings to identify contextually relevant information.
- **PDF-Based Knowledge Base:** Retrieves information from RTI-related PDF documents.
- **Hybrid Retrieval Approach:** Combines keyword-based and semantic retrieval techniques where implemented.
- **Evaluation System:** Includes an evaluation script and question dataset to assess chatbot performance.
- **RTI Documentation:** Includes supporting RTI rules and filing guidance.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Google Gemini API | AI-powered response generation |
| Gemini Embeddings | Semantic text representation |
| BM25 | Keyword-based document retrieval |
| RAG | Retrieval-Augmented Generation |
| CSV | Evaluation question dataset |
| Pytest | Testing |

## 🏗️ Project Structure

```text
RTI_Helper/
│
├── app.py                  # Main Streamlit application
├── rag.py                  # RAG and retrieval pipeline
├── rti_tools.py            # RTI-related utilities
├── check_setup.py          # Environment setup checker
├── evaluate.py             # Evaluation script
├── eval_questions.csv      # Evaluation dataset
├── requirements.txt       # Project dependencies
├── .env.example           # Example environment configuration
├── .gitignore             # Git ignored files
│
├── docs/
│   ├── RTI_English.pdf
│   └── RTI_Rules_and_Filing_Guide.txt
│
└── tests/
    └── test_rag.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/srutichaurasia6-ux/RTI_Helper-.git
```

### 2. Navigate to the project directory

```bash
cd RTI_Helper-
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API

- Create a Gemini API key through Google AI Studio.
- Open `.env.example`.
- Create a local `.env` file using the variable names expected by the application.
- Add your API key to the appropriate environment variable.

**Important:** Never upload your `.env` file or API key to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

The application should open in your browser.

## 🧪 Evaluation and Testing

The project includes an evaluation system to assess the chatbot.

Run the evaluation script:

```bash
python evaluate.py
```

Run the tests:

```bash
pytest
```

Evaluation results depend on the configured dataset, evaluation method and available API services.

## 📚 Knowledge Sources

The chatbot uses RTI-related documents as its knowledge base, including:

- Right to Information Act, 2005.
- RTI Rules and Filing Guide.

The accuracy and completeness of responses depend on the quality and currency of the available documents.

## 🎯 Project Objectives

- Make RTI-related legal information easier to understand.
- Improve access to information through conversational AI.
- Explore practical applications of Retrieval-Augmented Generation.
- Combine keyword search and semantic retrieval.
- Reduce unsupported answers through document-based retrieval.

## 🚀 Future Improvements

Planned areas for further development include:

- Hindi and English language support.
- RTI application drafting assistant.
- First appeal and second appeal guidance.
- Improved hybrid retrieval and reranking.
- More reliable citation verification.
- Conversation history and contextual follow-up questions.
- Improved offline functionality.
- Enhanced evaluation and performance monitoring.

## ⚠️ Disclaimer

RTI Helper is an educational project intended to provide general information about India's Right to Information Act, 2005.

It is not an official government application and does not replace professional legal advice.

Users should verify important legal information against current official government sources.

## 👩‍💻 Author

**Sruti Chaurasia**

Student Developer | AI & Python Enthusiast

GitHub: [@srutichaurasia6-ux](https://github.com/srutichaurasia6-ux)

---

⭐ If you find this project interesting, consider giving the repository a star!

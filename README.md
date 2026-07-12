uv init
uv venv
.\.venv\Scripts\Activate.ps1
v add langchain langchain-community ipykernel langchain-google-genai python-dotenv
uv run --active
uv add langchain-chroma langchain-community langchain-text-splitters pypdf reportlab
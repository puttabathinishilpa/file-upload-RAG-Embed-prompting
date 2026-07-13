import os
from ingest_file import ingest_file
from rag_chain import rag_chain

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def run_cli():
    # Path to your existing PDF
    pdf_path = os.path.join(UPLOAD_FOLDER, "upload_pdf.pdf")

    if os.path.exists(pdf_path):
        ingest_file(pdf_path)
    else:
        print("❌ upload_pdf.pdf not found in uploads folder.")
        return

    # Ask for system + user prompt
    system_prompt = input("Enter system prompt: ")
    user_prompt = input("Enter your question: ")
    cli_prompt = f"{system_prompt}\n\nUser: {user_prompt}"

    # Run RAG chain
    answer, context = rag_chain(cli_prompt)

    print("\n--- RAG Response ---")
    print("Answer:", answer)
    print("\nContext:\n", context)

if __name__ == "__main__":
    run_cli()

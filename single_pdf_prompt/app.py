from flask import Flask, request, render_template_string
import os
from single_pdf_prompt.ingest_file import ingest_file
from rag_chain import rag_chain
import webbrowser
import threading


app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

HTML_TEMPLATE = """
<!doctype html>
<title>PDF RAG Query</title>
<h1>Ask questions about the existing PDF</h1>
<form method=post>
  <label>Enter your question:</label><br>
  <input type=text name=question>
  <input type=submit value=Ask>
</form>

{% if answer %}
  <h2>Answer:</h2>
  <p>{{ answer }}</p>
  <h3>Context:</h3>
  <pre>{{ context }}</pre>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def query_existing_pdf():
    answer, context = None, None

    # Path to your existing PDF
    pdf_path = os.path.join(UPLOAD_FOLDER, "./upload_pdf.pdf")

    # Ingest once when the app starts (optional)
    if os.path.exists(pdf_path):
        ingest_file(pdf_path)
    else:
        return "❌ upload_pdf.pdf not found in uploads folder."

    if request.method == "POST":
        question = request.form["question"]
        answer, context = rag_chain(question)

    return render_template_string(HTML_TEMPLATE, answer=answer, context=context)

# CLI mode for system + user prompt
def run_cli():
    system_prompt = input("Enter system prompt: ")
    user_prompt = input("Enter your question: ")
    full_prompt = f"{system_prompt}\n\nUser: {user_prompt}"
    answer, context = rag_chain(full_prompt)
    print("\n--- RAG Response ---")
    print("Answer:", answer)
    print("\nContext:\n", context)

if __name__ == "__main__":
    mode = input("Run in (web/cli): ").strip().lower()
    if mode == "cli":
        run_cli()
    # else:
    #     # Auto-open browser for web mode
    #     def open_browser():
    #         webbrowser.open_new("http://127.0.0.1:5000")
    #     threading.Timer(1.0, open_browser).start()
    #     app.run(debug=True)

# if __name__ == "__main__":
    # Automatically open the browser after Flask starts
    # def open_browser():
    #     webbrowser.open_new("http://127.0.0.1:5000")

    # threading.Timer(1.0, open_browser).start()
    # app.run(debug=True)

# Expected Questions & Answers
# Here’s a list of valid questions your RAG system can answer based on the PDF:

# Q: What is the purpose of this document?
# A: It is a fictional HR policy provided for demonstration purposes only.

# Q: What are employees expected to do?
# A: Employees are expected to understand and comply with organizational standards.

# Q: What should managers ensure?
# A: Managers should ensure fair and consistent implementation of the policy.

# Q: What happens if someone violates the policy?
# A: Violations may result in coaching, corrective action, or disciplinary measures depending on severity.

# Q: Where should employees direct questions?
# A: Questions should be directed to the HR department.

# Q: Who is the author of this document?
# A: The author is Shilpa.

# ❌ Questions That Should Return “I do not know”
# Your RAG pipeline should respond with “I do not know” if asked about things not in the PDF, for example:

# “What is the company name?”

# “What is the HR department’s phone number?”

# “What is the leave policy?”

# “What is the salary structure?”

# “What is the disciplinary process timeline?”

# “Does this policy apply to contractors?”

# Since none of these details are in the document, the correct response is “I do not know”.
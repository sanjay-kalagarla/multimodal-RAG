Multimodal RAG over PDFs

What this is
I made a small RAG pipeline that works on both text and images. You ask a question, it finds the related
text chunks and images from my data folder and gives both to a vision LLM to answer. Follow up
questions work too.

Folder
README.md
multimodal.ipynb   all the code
reqs.txt
data/pdfs          3 PDFs (LayoutParser paper, egg shell corrosion inhibitor page, Chevron gas page)
data/images        CLIP diagram, dog photo, sheep farm photo
data/txt           CLIP readme, CLIP model card, FAISS readme
data/extracted     images pulled out of the PDFs
outputs            stats, chart, hit rate (insights.md comes here after the LLM cells run)

How it works
1. PyMuPDF takes text and images out of the PDFs. Very small images are skipped.
2. Text is split into 250 character chunks because CLIP only reads 77 tokens.
3. CLIP (ViT-B-32, LAION-400M weights through open_clip) embeds text and images into one vector space.
4. Everything goes into one FAISS index using LangChain.
5. Retrieval: MMR for text, plain similarity for images. They are searched separately because
   text-image scores in CLIP are much lower than text-text, so images got buried in a single list.
6. Follow up questions are rewritten using the chat history before searching.
7. Retrieved images are sent to the LLM as base64 along with the text.
8. The LLM also writes 3 insights per document and one line per image.

How to run
uv venv
source .venv/bin/activate        (windows: .venv\Scripts\activate)
uv pip install -r reqs.txt
make a file called .env with     OPENAI_API_KEY=your_key
jupyter notebook multimodal.ipynb

The model is gpt-6-luna by default, add LLM_MODEL=... in .env to change it.
First run downloads about 600 MB of CLIP weights into models/.
Without an API key everything except the LLM cells still runs.

Note on uv: we used the uv package manager because it is faster than pip at downloading and installing packages.

Results (retrieval only, 13 text queries and 3 image queries that I wrote by hand)
k    text similarity    text MMR    image
1    0.92               0.92        0.67
3    1.00               1.00        0.67
5    1.00               1.00        1.00

Limitations
- The test set is very small, so these numbers only show the pipeline works. Not a real benchmark.
- MMR made no difference to hit rate on this set.
- CLIP is weak on diagrams and charts. The CLIP architecture diagram ranks below some paper figures.
- LLM answers are not evaluated.
- Vector graphics in PDFs are not extracted, only embedded images.

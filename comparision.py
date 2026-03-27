import pytesseract
import fitz
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text(pdf):

    doc = fitz.open(pdf)

    text=""

    for page in doc:

        text += page.get_text()

    return text


def semantic_similarity(t1,t2):

    emb1 = model.encode([t1])

    emb2 = model.encode([t2])

    return cosine_similarity(emb1,emb2)[0][0]


pdf1="F:\\LLMOps\\llmops7.pdf"
pdf2="F:\\LLMOps\\llmops7.pdf"

text1 = extract_text(pdf1)

text2 = extract_text(pdf2)

score = semantic_similarity(text1,text2)

print("Similarity:",score)
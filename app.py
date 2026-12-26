from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from rag import Assistant, ROOT

app = FastAPI(title='FinBase policy assistant', version='1.0')
bot = Assistant()


class Question(BaseModel):
    question: str = Field(min_length=1,max_length=350)
    previous: str = Field(default='',max_length=350)


@app.get('/',include_in_schema=False)
def home():
    return HTMLResponse((ROOT/'index.html').read_text('utf8').replace('const browserMode=true','const browserMode=false'))


@app.get('/health')
def health():
    return {'passages':len(bot.docs),'documents':len({c['file'] for c in bot.docs})}


@app.get('/policy/{name}')
def policy(name:str):
    if name not in {c['file'] for c in bot.docs}:
        raise HTTPException(404)
    return FileResponse(ROOT/name,media_type='application/pdf')


@app.post('/ask')
def ask(body: Question):
    q = body.question.strip()
    if not q:
        raise HTTPException(422,'Type a question.')
    return bot.ask(q,body.previous.strip())


"""VLM local et agent LangGraph : aucun accès aux annotations pendant l'inférence."""
from pathlib import Path
import re, json, time, unicodedata
from typing import TypedDict
from PIL import Image
import torch
from isic_tools import DEVICE, Segmenter, FeatureTool, ClassTool, geometry, rgb_read, DISCLAIMER

MODEL_ID='HuggingFaceTB/SmolVLM-500M-Instruct'
class LocalVLM:
    def __init__(self,model_id=MODEL_ID):
        from transformers import AutoProcessor, AutoModelForVision2Seq
        self.model_id=model_id
        self.processor=AutoProcessor.from_pretrained(model_id)
        self.model=AutoModelForVision2Seq.from_pretrained(model_id,torch_dtype=torch.float16 if DEVICE.type=='cuda' else torch.float32).to(DEVICE).eval()
    @torch.inference_mode()
    def __call__(self,path,question,evidence=None,max_tokens=100):
        with Image.open(path) as im: image=im.convert('RGB'); image.thumbnail((768,768))
        prompt='Research prototype for dermoscopic images. Do not invent findings or give a clinical diagnosis. '+question
        if evidence is not None:
            prompt+='\nSpecialized tool predictions (not ground truth; may be wrong): '+json.dumps(evidence,ensure_ascii=False)+'\nUse relevant tool predictions when answering.'
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text=self.processor.apply_chat_template(messages,add_generation_prompt=True)
        inputs=self.processor(text=text,images=[image],return_tensors='pt').to(DEVICE)
        if 'pixel_values' in inputs: inputs['pixel_values']=inputs['pixel_values'].to(next(self.model.parameters()).dtype)
        ids=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False)
        return self.processor.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()

def normalize(t): return ''.join(c for c in unicodedata.normalize('NFKD',t.lower()) if not unicodedata.combining(c))

def choose_tools(question):
    # Routage déterministe : explicable, mais limité aux intentions prévues.
    q=normalize(question); tools=[]
    if any(w in q for w in ['contour','forme','shape','area','superficie','surface','asym','circular','perimeter','perimetre','where','localis','localiz','ou se','segment','couleur','color','portion','percent']): tools.append('geometry')
    if any(w in q for w in ['feature','caracteristique','pigment','network','reseau','streak','strie','milia','kyste','texture']): tools.append('features')
    if any(w in q for w in ['melanom','keratos','keratos','querat','cancer','malign','benign','diagnos','category','categorie','classif','type de lesion']): tools.append('classification')
    if any(w in q for w in ['ocr','text','texte','ecrit','written','inscription']): tools.append('ocr')
    if not tools and any(w in q for w in ['describe','decris','description','analyse','analyze','caracteris']): tools=['geometry','features','classification']
    return tools

class AgentState(TypedDict,total=False):
    image_path:str
    question:str
    tools:list[str]
    evidence:dict
    errors:dict
    answer:str

class MedicalAgent:
    def __init__(self,root,vlm,enable_ocr=False):
        from langgraph.graph import StateGraph, START, END
        self.root=Path(root); self.vlm=vlm; self.enable_ocr=enable_ocr
        self._tools={}; self.reader=None
        graph=StateGraph(AgentState)
        graph.add_node('route',lambda s:{'tools':choose_tools(s['question'])})
        graph.add_node('specialists',self.specialists)
        graph.add_node('answer',self.answer)
        graph.add_edge(START,'route')
        graph.add_conditional_edges('route',lambda s:'specialists' if s['tools'] else 'answer',{'specialists':'specialists','answer':'answer'})
        graph.add_edge('specialists','answer'); graph.add_edge('answer',END)
        self.graph=graph.compile()
    def tool(self,name,path):
        if name=='geometry':
            if name not in self._tools:self._tools[name]=Segmenter(self.root)
            return geometry(self._tools[name](path),rgb_read(path))
        if name=='features':
            if name not in self._tools:self._tools[name]=FeatureTool(self.root)
            return self._tools[name](path)
        if name=='classification':
            if name not in self._tools:self._tools[name]=ClassTool(self.root)
            return self._tools[name](path)
        if name=='ocr':
            if not self.enable_ocr: raise RuntimeError('OCR optionnel désactivé')
            import easyocr
            if self.reader is None:self.reader=easyocr.Reader(['fr','en'],gpu=DEVICE.type=='cuda')
            return {'recognized_text':self.reader.readtext(rgb_read(path),detail=0)}
        raise KeyError(name)
    def specialists(self,s):
        evidence={}; errors={}
        for name in s['tools']:
            try:evidence[name]=self.tool(name,s['image_path'])
            except Exception as e:errors[name]=str(e)
        return {'evidence':evidence,'errors':errors}
    def answer(self,s):
        return {'answer':self.vlm(s['image_path'],s['question'],{'results':s.get('evidence',{}),'unavailable_tools':list(s.get('errors',{}))})}
    def __call__(self,path,question):
        return self.graph.invoke({'image_path':str(path),'question':question,'evidence':{},'errors':{}})

import React,{useState} from "react";
import {createRoot} from "react-dom/client";
import "./style.css";
type Source={id:number;source:string;position:number;text:string;hybrid_score:number};
type Answer={answer:string;sources:Source[]};
async function post(path:string,body:object){
 const response=await fetch("/api/"+path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 const data=await response.json();
 if(!response.ok) throw new Error(typeof data.detail==="string"?data.detail:"Request failed");
 return data;
}
function App(){
 const [source,setSource]=useState(""),[text,setText]=useState(""),[query,setQuery]=useState(""),[busy,setBusy]=useState(false),[error,setError]=useState(""),[status,setStatus]=useState(""),[result,setResult]=useState<Answer|null>(null);
 async function run(action:()=>Promise<void>){setBusy(true);setError("");try{await action()}catch(e){setError(e instanceof Error?e.message:"Request failed")}finally{setBusy(false)}}
 return <main><header><small>DOCUMENT INTELLIGENCE / RAG</small><h1>Enterprise knowledge assistant</h1><p>Index documents, ask questions and inspect the evidence.</p></header><div className="grid"><section><h2>1. Index a document</h2><form onSubmit={e=>{e.preventDefault();void run(async()=>{setStatus("");const d=await post("documents",{source,text});setStatus("Indexed "+d.chunks+" chunks");})}}><label>Source name<input required maxLength={200} value={source} onChange={e=>setSource(e.target.value)}/></label><label>Document text<textarea required maxLength={300000} rows={10} value={text} onChange={e=>setText(e.target.value)}/></label><button disabled={busy}>Index document</button></form><p role="status">{status}</p></section><section><h2>2. Ask a question</h2><form onSubmit={e=>{e.preventDefault();void run(async()=>{setResult(null);setResult(await post("ask",{query,k:5}));})}}><label>Question<textarea required maxLength={4000} rows={4} value={query} onChange={e=>setQuery(e.target.value)}/></label><button disabled={busy}>Generate answer</button></form>{result&&<><h3>Answer</h3><p className="answer">{result.answer}</p><h3>Evidence</h3>{result.sources.map(s=><details key={s.id}><summary>[{s.id}] {s.source} · chunk {s.position+1}</summary><p>{s.text}</p></details>)}</>}</section></div>{busy&&<p role="status">Processing request…</p>}{error&&<p role="alert">{error}</p>}<footer>Prototype · Documents are held in memory until the server restarts.</footer></main>
}
createRoot(document.getElementById("root")!).render(<App/>);

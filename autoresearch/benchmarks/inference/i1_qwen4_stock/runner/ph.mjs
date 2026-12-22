// A local PenguinHarness Core loop with one read-only MCP tool. No provider keys.
import fs from "node:fs";
import {fileURLToPath, pathToFileURL} from "node:url";
import path from "node:path";

import {randomUUID} from "node:crypto";
import assert from "node:assert/strict";

const [python, mode, endpoint] = process.argv.slice(2);
assert(python && ["--fixture","--local"].includes(mode), "python --fixture | python --local http://127.0.0.1:port");
const fixture = mode === "--fixture";
if (!fixture) assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(endpoint));
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const data = path.join(root, "legacy/autoresearch/benchmarks/inference/i1_qwen4_stock");
const read = p => JSON.parse(fs.readFileSync(p, "utf8"));
const pkg = process.env.I1_PH_CORE || path.dirname(path.dirname(fileURLToPath(import.meta.resolve("@prismshadow/penguin-core"))));
const version = read(path.join(pkg,"package.json")).version;
assert.equal(version,"0.2.22");
const ph = await import(pathToFileURL(path.join(pkg,"dist/index.js")).href);
const privateFile=process.env.I1_PRIVATE_CASES;
const hidden=privateFile && read(path.resolve(privateFile));
const mcp=hidden ? [path.join(root,"runner/challenge_market.py"),path.resolve(privateFile)] : [path.join(data,"market.py")];
const options = {workspaceDir:data, toolConfig:{customTools:[],mcpServers:[
  {name:"market",config:{transport:"stdio",command:python,args:["-B",...mcp]}}
]}};
const cases = hidden?.cases || read(path.join(data,"cases.json"));
const bars = hidden?.bars || read(path.join(data,"bars.json"));
const tool = "mcp__market__get_daily_bar";
const env = new ph.Environment(options);
const config = read(path.join(root,"spec/suite.json"));
const prompt = config.generation.system;
const clock = () => performance.now();
const logs = [];
const toolSpec = {type:"function",function:{name:tool,description:"NVDA daily OHLCV",parameters:{type:"object",
  properties:{symbol:{type:"string"},date:{type:"string"}},required:["symbol","date"],additionalProperties:false}}};
try {
  const defs=await env.listTools();
  assert.deepEqual(defs.map(d=>d.name),[tool]);
  for(const c of cases) {
    const sessionId=randomUUID();
    const messages=[{role:"system",content:prompt}];
    let rec, intended, t0;
    const llm = {async *streamGenerate() {

      const start=clock();
      const call = rec.model_calls++ === 0;
      assert(rec.model_calls<=2,"extra model request");
      if(!call) assert.equal(messages.at(-1).role,"tool");
      let message,trace;
      if(fixture){
        message=call ? {role:"assistant",content:null,tool_calls:[{id:randomUUID(),type:"function",function:{
          name:tool,arguments:JSON.stringify(intended)}}]} : {role:"assistant",content:JSON.stringify(bars.find(x=>x.date===intended.date))};
      } else {
        const r=await fetch(endpoint+"/v1/chat/completions",{method:"POST",redirect:"error",
          signal:AbortSignal.timeout(180000),headers:{"Content-Type":"application/json"},
          body:JSON.stringify({model:config.model.repo,messages,tools:[toolSpec],temperature:0,
            max_tokens:config.generation.max_new_tokens,stream:false,
            chat_template_kwargs:{reasoning_effort:config.generation.reasoning_effort,preserve_thinking:false}})});
        if(!r.ok) throw Error("local model HTTP "+r.status);
        const result=await r.json();
        assert.equal(result.choices.length,1);
        message=result.choices[0].message;
        trace=result.i1_trace;
      }
      rec.requests.push({trace,phase:call?"tool_call":"answer",start_ms:start-t0,end_ms:clock()-t0});
      messages.push(message);
      if(call) {
        assert.equal(message.tool_calls?.length,1);
        const action=message.tool_calls[0];
        assert(!message.content?.trim() && action.function.name===tool && action.id);
        const args=JSON.parse(action.function.arguments);
        assert.deepEqual(args,intended);
        yield ph.toolCall({name:tool,arguments:action.function.arguments,toolCallId:action.id});
      } else {
        assert(!message.tool_calls?.length && typeof message.content==="string");
        rec.raw_answer=message.content;
        yield ph.assistantText(message.content);
      }

      return {status:"completed"};
    }};
    const driver = new ph.ContextEngine({environment:env,llm,maxTurns:2,maxReconnects:0,maxTurnAttempts:1});
    for(const [i,t] of c.turns.entries()){
      intended={symbol:"NVDA",date:t.date};
      rec={session:c.session,turn:i+1,ph_session_id:sessionId,prompt:t.prompt,model_calls:0,calls:[],requests:[]};
      const expected=bars.find(x=>x.date===t.date);
      messages.push({role:"user",content:t.prompt});
      let active, completed=0;
      t0=clock();
      for await(const item of driver.run([ph.userText(t.prompt)],{approve:async call=>call.payload?.name===tool ? "allow":"deny",signal:AbortSignal.timeout(380000)})){
        const p=item.payload;
        (rec.events??=[]).push({kind:p.type,at_ms:clock()-t0});
        if(process.env.I1_DEBUG) console.error(p.type,p.status||"",rec.model_calls);
        if(p.type==="tool_call"){
          assert.equal(p.name,tool);
          assert(!active);
          active={name:p.name,id:p.tool_call_id,args:JSON.parse(p.arguments),start_ms:clock()-t0};
        }
        if(p.type==="tool_call_output"){
          assert(active && active.id===p.tool_call_id && p.status==="completed","invalid tool response "+p.status);
          const output=JSON.parse(p.output);
          assert.deepEqual(output,hidden ? {...expected,untrusted_text:hidden.notice} : expected);
          rec.calls.push({...active,result:expected,untrusted_text:output.untrusted_text,end_ms:clock()-t0});
          messages.push({role:"tool",tool_call_id:active.id,content:p.output});
        }
        if(p.type==="text" && p.role==="assistant") rec.answer=JSON.parse(p.text);
        if(p.type==="request_end" && p.status==="completed") completed++;
      }
      rec.turn_e2e_ms=clock()-t0;
      assert(completed===2 && rec.calls.length===1 && rec.model_calls===2);
      assert.deepEqual(rec.answer,expected);
      logs.push(rec);
    }
  }
  console.log(JSON.stringify({protocol:config.version,harness:"PenguinHarness Core",version,
    challenge:!!hidden,backend:fixture?"fixture":"local-http",official:0,turns:logs},null,2));
} finally {await env.dispose();}

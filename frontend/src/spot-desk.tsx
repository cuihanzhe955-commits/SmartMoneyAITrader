import React, { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, ChartCandlestick, ChartNoAxesCombined, BellRing, BrainCircuit,
  ChevronRight, ChevronDown, Check, CircleAlert, Clock3, Cpu,
  ExternalLink, Eye, EyeOff, History, Info, Layers3, LayoutDashboard, Link2, ListFilter,
  LockKeyhole, MonitorDown, Pause, Play, Radio, RefreshCw, Search, ShieldCheck,
  TrendingUp, Unplug, WalletCards, Waves, X, type LucideIcon,
} from "lucide-react";
import "./spot-desk.css";

type Point = [number, number];
type Candle = [number, number, number, number, number, number];
type Dict<T> = Record<string, T>;
type Value = number | null | undefined;
type Quote = { bid:number; ask:number; bid_qty:number; ask_qty:number; ts:number; last:number; quote_volume:number; change_pct?:number };
type Book = { cash?:string; nav?:number|null; fee?:string; other_fees?:Dict<string>; inventory?:Dict<string>;
  uncertain?:number; missed?:string[]; unpriced?:string[]; stale?:boolean; count?:number; deadline?:number;
  reasons?:Dict<string>; drawdown?:number; equity?:Point[]; gaps?:number };
type Trade = { ts:number; sym:string; side:string; status:string; amount?:string; qty?:string; fees?:Dict<string>;
  ref?:string; px:string; slip?:string };
type Key = "paper.ai" | "paper.half" | "demo";
type View = "overview" | "ledger" | "model" | "account";
type Action = "connect" | "sync" | "test" | "arm" | "pause" | "disconnect" | "manage" | "tray";
type Row = {time:number; predicted:number|null; trained:number};
type Feedback = {
  start:number;ts:number;phase:"collecting"|"complete"|"interrupted"|"stale";
  issued:number;scored:number;trained:number;pending:number;missed:number;
  capable:number;signals:number;profitable:number;raw:Value;calibrated:Value;flat:Value;
};
type Snap = {
  feedback?:Feedback;
  now:number; symbols:string[]; selected:string; ticks:number; feed:string; loading:boolean; learning:string; fault?:string;
  quotes:Dict<Quote>; sources:Dict<string>; clock:{enabled:boolean; verified:boolean; offset?:number; at?:number; rtt?:number};
  tape:{totals:{pending?:number; scored?:number; missed?:number}; evaluation:{n?:number;mae?:number;flat_mae?:number;
    nonzero?:number;hit?:number}; rows:Dict<Row>}; tape_note:string;
  weekly:{weekly?:string;decision?:string;device?:string;cutoff?:string;outcome?:string;targets?:Dict<number>;
    half?:Dict<number>;values?:{weekly_return?:Dict<number[]>; adverse?:Dict<number[]>}};
  learned:{added?:number;trained?:number;reviewed?:number;eligible?:number;capital?:number};
  local:Dict<Book>; local_note:Dict<string>; book:Book; trades:Dict<Trade[]>;
  indicative_cost?:Dict<number>;
  account:{connected:boolean; ready:boolean; tested:boolean; free?:string|null; open?:number|null; unresolved:number};
  demo_service?:{phase?:string;last_step?:number|null;read_retries?:number};
  checked_at?:number|null; busy:boolean; armed:boolean; demo_note:string; messages:[number,string][];
  history?:{points:Point[];daily:Point[];candles?:Candle[];directions?:number;evaluated:number;mae?:number;base_mae?:number;hit?:number;
    missing:number;trained:number;last_event?:number;last_score?:number;breaks:number}; history_error?:string;
};
type DeskBridge = {read:(s:string, cb:(r:string)=>void)=>void; act:(a:Action, cb:(r:string)=>void)=>void};
declare global {
  interface Window {
    qt:{webChannelTransport: unknown};
    QWebChannel: new (transport:unknown, done:(ch:{objects:{desk:DeskBridge}})=>void)=>unknown;
  }
}
let channel:Promise<DeskBridge>|undefined;
const getBridge = () => channel ??= new Promise<DeskBridge>((resolve,reject)=>{
  if (!window.qt || !window.QWebChannel) return reject(new Error("桌面通道未就绪"));
  new window.QWebChannel(window.qt.webChannelTransport, ch=>resolve(ch.objects.desk));
});
const valid = (v:Value):v is number => typeof v==="number" && Number.isFinite(v);
const num = (v:Value, d=2, min=d)=>valid(v)?v.toLocaleString("en-US",{minimumFractionDigits:min,maximumFractionDigits:d}):"—";
const price = (v:Value)=>valid(v)?num(v,v>=1000?2:v>=100?3:v>=1?4:6,2):"—";
const signed = (v:Value,d=2)=>valid(v)?(v>0?"+":"")+num(v,d):"—";
const delta = (v:Value,d=2)=>valid(v)?signed(v,d)+"%":"—";
const pct = (v:Value,d=2)=>valid(v)?num(v*100,d)+"%":"—";
const bp = (v:Value)=>valid(v)?v>0&&v<.000001?"<0.01 bp":num(v*10000,2)+" bp":"—";
const tone = (v:Value)=>!valid(v)||v===0?"":v>0?"up":"down";
const clean = (s:string)=>s.replace(/USDT$/,"");
const cash = (v:string|null|undefined,d=2)=>v!=null?num(Number(v),d):"—";
const compact=(n:Value)=>!valid(n)?"—":n>=1e8?num(n/1e8,2)+" 亿":n>=1e4?num(n/1e4,1)+" 万":num(n);
const pad=(n:number)=>String(n).padStart(2,"0");
function clock(t:Value, date=false, seconds=false) {
  if (!valid(t)) return "—";
  const d = new Date(t);
  return (date?pad(d.getMonth()+1)+"/"+pad(d.getDate())+" ":"")+pad(d.getHours())+":"+pad(d.getMinutes())+(seconds?":"+pad(d.getSeconds()):"");
}
function day(t:number) {const d=new Date(t);return pad(d.getUTCMonth()+1)+"/"+pad(d.getUTCDate());}
const fresh=(s:Snap, q?:Quote)=>!!q && s.now-q.ts>=-2000 && s.now-q.ts<=6000;
const freshSignal=(s:Snap, r?:Row)=>!!r&&s.now>=r.time&&s.now-r.time<300000;
const ledgerNames:Record<Key,string>={"paper.ai":"AI 策略","paper.half":"固定半仓",demo:"币安 Demo"};
const nav:{id:View;title:string;icon:LucideIcon}[]=[
  {id:"overview",title:"市场总览",icon:LayoutDashboard},{id:"ledger",title:"资产与成交",icon:WalletCards},
  {id:"model",title:"模型学习",icon:BrainCircuit},{id:"account",title:"模拟账户",icon:ShieldCheck},
];
const tints:Dict<string>={ BTC:"#f6a43a", ETH:"#8596ff", NEAR:"#93dcd6", UNI:"#f187bc", FIL:"#459cf8",
  AAVE:"#ac94ef",TRX:"#fc7880",THETA:"#61dbca",ALGO:"#c3cddd",VET:"#70a5fd",LTC:"#a4b4e3",BCH:"#55ca9c",XLM:"#c6d4ee",ETC:"#46cd9d",DOT:"#f973ae",ATOM:"#a699ff" };
function Coin({symbol}:{symbol:string}) {
  const name=clean(symbol);
  return <span className={"coin coin-"+name} style={{"--tint":tints[name]??"#8da6ca"} as React.CSSProperties} aria-hidden>
    {name==="ETH"?<svg viewBox="0 0 20 26"><path d="M10 1 2 13l8 4 8-4zM2 15l8 10 8-10-8 5z" fill="currentColor"/><path d="M10 1v16l8-4zM10 20v5l8-10z" fill="#171e30" opacity=".34"/></svg>:
      ({BTC:"₿",LTC:"Ł",ATOM:"⚛",ALGO:"Ⱥ",FIL:"ƒ",BCH:"₿",DOT:"●",XLM:"✦",THETA:"Θ"} as Dict<string>)[name]??name[0]}
  </span>;
}
function Brand(){return <div className="brand"><svg viewBox="0 0 40 40" aria-hidden><rect width="40" height="40" rx="11" fill="var(--mint)"/><path d="m8 25 8-11 8 11 8-11" fill="none" stroke="#091b1d" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round"/></svg><span>Smart Money<span className="brand-sub"> AI Trader</span></span></div>}
function Binance(){return <svg className="binance" viewBox="0 0 24 24" aria-label="Binance" fill="currentColor">
  <path d="M12 0l7 7-2.6 2.6L12 5.2 7.6 9.6 5 7zM12 24l7-7-2.6-2.6-4.4 4.4-4.4-4.4L5 17zM0 12l3-3 3 3-3 3zM18 12l3-3 3 3-3 3zM8 12l4-4 4 4-4 4z"/></svg>}
function Pill({children,kind=""}:{children:ReactNode;kind?:string}){return <span className={"pill "+kind}>{children}</span>}
function Head({icon:Icon,children,side}:{icon:LucideIcon;children:ReactNode;side?:ReactNode}){
  return <div className="panel-head"><h2><Icon size={17}/>{children}</h2>{side}</div>;
}
function Pair({label,children}:{label:ReactNode;children:ReactNode}){
  return <div className="pair"><span>{label}</span><strong>{children}</strong></div>;
}
function Empty({children}:{children:ReactNode}){return <div className="empty"><Layers3 size={22}/><span>{children}</span></div>}
type Ops={s:Snap;go:(v:View,scope?:Key)=>void;act:(a:Action)=>void;pick:(sym:string)=>void;hide:boolean;toggle:()=>void;privateHide:boolean;togglePrivate:()=>void};
function executionCurrent(s:Snap){
  return s.armed && s.demo_service?.phase==="running";
}
function runningLabel(s:Snap){
  return executionCurrent(s)?"模拟运行中":s.demo_service?.phase==="starting"?"启动核验中":"状态待核验";
}
function status(s:Snap){
  const a=s.account;
  if(a.unresolved)return "需对账";
  if(s.armed)return runningLabel(s);
  if(s.busy)return "核对中";
  if(s.demo_service?.phase==="paused")return "模拟已暂停";
  return a.connected?(a.ready?(a.tested?"已验证委托":"已连接"):"仅查看"):"未连接";
}
function Watch({s,pick}:Ops){
  const [query,setQuery]=useState(""),[sort,setSort]=useState(0);
  const symbols=s.symbols.filter(x=>x.includes(query.trim().toUpperCase().replace("/","")));
  if(sort)symbols.sort((a,b)=>{
    const l=s.quotes[a], r=s.quotes[b];
    if(!fresh(s,l)||!valid(l?.change_pct))return !fresh(s,r)||!valid(r?.change_pct)?0:1;
    if(!fresh(s,r)||!valid(r?.change_pct))return -1;
    return sort*(r.change_pct-l.change_pct);
  });
  return <aside className="panel watch">
    <Head icon={Radio} side={<span className="count">{s.symbols.filter(x=>fresh(s,s.quotes[x])).length} / {s.symbols.length}</span>}>现货市场</Head>
    <label className="search"><Search size={15}/><input aria-label="搜索币种" value={query} onChange={e=>setQuery(e.target.value)}
      onKeyDown={e=>{if(e.key==="Escape")setQuery(""); if(e.key==="Enter"&&symbols.length)pick(symbols[0])}} placeholder="搜索交易对"/>
      {query&&<button onClick={()=>setQuery("")} aria-label="清空"><X size={13}/></button>}</label>
    <div className="watch-label"><span>币种</span><span>最新价</span><button title="按 24 小时涨跌排序" onClick={()=>setSort(sort===0?1:sort===1?-1:0)}>24h {sort?(sort>0?"↓":"↑"):<ChevronDown size={12}/>}</button></div>
    <div className="watch-scroll">{symbols.map(symbol=>{
      const q=s.quotes[symbol],live=fresh(s,q);
      return <button key={symbol} aria-pressed={symbol===s.selected} className={"watch-row "+(symbol===s.selected?"chosen":"")} onClick={()=>pick(symbol)}>
        <span><Coin symbol={symbol}/>{clean(symbol)}</span>
        <b className={live?"":"dim"}>{price(q?.last)}</b>
        <span className={live?tone(q.change_pct):"dim"}>{live?delta(q.change_pct):q?"过期":"—"}</span>
      </button>
    })}{symbols.length===0&&<Empty>未找到对应交易对</Empty>}</div>
  </aside>;
}


function Plot({points,daily=false,nav=false,bars}:{points:Point[];daily?:boolean;nav?:boolean;bars?:Candle[]}){
  const ref=useRef<HTMLDivElement>(null);
  const [size,setSize]=useState([510,285]),[focus,setFocus]=useState<number|null>(null);
  const uid=React.useId().replace(/[^a-zA-Z0-9]/g,"");
  useEffect(()=>{
    const observer=new ResizeObserver(([r])=>setSize([Math.floor(r.contentRect.width),Math.floor(r.contentRect.height)]));
    if(ref.current)observer.observe(ref.current);
    return ()=>observer.disconnect();
  },[]);
  const [w,h]=size;
  const candles=bars?.length && bars.length===points.length && bars.every(([t,,,,c],i)=>t===points[i][0]&&c===points[i][1])?bars:null;
  const ys=candles?candles.flatMap(([, ,high,low])=>[low,high]):points.map(([,v])=>v);
  const lo=ys.length?Math.min(...ys):0, hi=ys.length?Math.max(...ys):0;
  const span=Math.max(hi-lo,(Math.abs(lo)||1)*0.00001), range=span*1.25;
  const xmin=points[0]?.[0]??0, xmax=points.at(-1)?.[0]??0;
  const fullBottom=h-26, volumeHeight=candles?Math.max(29,Math.round(h*.18)):0;
  const left=candles?14:9, top=11, right=w-(w<435?79:91), bottom=fullBottom-volumeHeight;
  const candleWidth=Math.max(3,Math.min(14, (right-left)/points.length*.63));
  const maxVolume=candles?Math.max(...candles.map(c=>c[5]),1):1;
  const xp=(ts:number)=>left+(right-left)*(ts-xmin)/Math.max(1,xmax-xmin);
  const yp=(v:number)=>top+(bottom-top)*((lo+hi)/2+range/2-v)/range;
  const axis=(v:number)=>nav?num(v,3):price(v);
  const color=nav?"var(--blue)":candles?(candles.at(-1)![4]>=candles.at(-1)![1]?"var(--mint)":"var(--red)"):
    points.length&&points.at(-1)![1]<points[0][1]?"var(--red)":"var(--mint)";
  const parts:Point[][]=[];
  for(const row of points){
    const prev=parts.at(-1)?.at(-1);
    if(!prev|| (daily?row[0]-prev[0]>86401000: Math.floor(row[0]/60000)-Math.floor(prev[0]/60000)>1)) parts.push([]);
    parts.at(-1)!.push(row);
  }
  const last=points.at(-1);
  const current=valid(focus)?points[focus]:null;
  const candle=candles&&valid(focus)?candles[focus]:null;
  const labelCount=Math.min(points.length,w>=680?6:w>=430?5:3);
  const timeText=(ts:number)=>daily?day(ts):clock(ts,xmax-xmin>12*3600000);
  return <div ref={ref} className="plot" tabIndex={0} aria-label={(nav?"账本净值":daily?"每日收盘价":"每分钟盘口中间价")+"，方向键查看单点"}
    onKeyDown={e=>{
      if(e.key==="Escape")setFocus(null);
      if(["ArrowRight","ArrowLeft"].includes(e.key)){
        e.preventDefault();setFocus(Math.max(0,Math.min(points.length-1,(focus??points.length-1)+(e.key==="ArrowRight"?1:-1))));
      }
    }} onBlur={()=>setFocus(null)} onPointerLeave={()=>setFocus(null)}
    onPointerMove={e=>{
      const x=e.clientX-e.currentTarget.getBoundingClientRect().left;
      let i=0;for(let j=1;j<points.length;j++)if(Math.abs(xp(points[j][0])-x)<Math.abs(xp(points[i][0])-x))i=j;
      setFocus(i);
    }}>
    {points.length<2||!last?<Empty>{points.length===1?"已记录首个采样点，等待下一次采样":"等待有效采样记录"}</Empty>:
      <svg width="100%" height="100%" viewBox={"0 0 "+w+" "+h} role="img" aria-label={points.length+" 个采样点，"+(parts.length-1)+" 处中断"}>
        <defs><linearGradient id={"area"+uid} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity=".25"/><stop offset="100%" stopColor={color} stopOpacity=".008"/>
        </linearGradient></defs>
        {[0,1,2,3,4].map(i=>{
          const y=top+(bottom-top)*i/4,v=(hi+lo)/2+range*(.5-i/4);
          return <g key={i}><line x1={left} x2={right+4} y1={y} y2={y} className="grid-line"/>
            {Math.abs(y-yp(last[1]))>18&&<text x={w-6} y={y+4} textAnchor="end">{axis(v)}</text>}</g>
        })}
        {Array.from({length:labelCount},(_,i)=>{
          const ts=daily?points[Math.round((points.length-1)*i/(labelCount-1))][0]:xmin+(xmax-xmin)*i/(labelCount-1),x=xp(ts);
          return <g key={i}><line x1={x} x2={x} y1={top} y2={fullBottom} className="grid-line v"/>
            <text x={x} y={h-5} textAnchor={i===0?"start":i===labelCount-1?"end":"middle"}>{timeText(ts)}</text></g>
        })}
        {candles?candles.map(([t,o,high,low,c,volume])=>{
          const ink=c>=o?"var(--mint)":"var(--red)", x=xp(t);
          const barHeight=Math.max(1,volume/maxVolume*(volumeHeight-7));
          return <g className="candle" key={t} fill={ink}>
            <line x1={x} x2={x} y1={yp(high)} y2={yp(low)} stroke={ink} strokeWidth="1.25"/>
            <rect x={x-candleWidth/2} y={yp(Math.max(o,c))} width={candleWidth} height={Math.max(1.5,Math.abs(yp(o)-yp(c)))} rx="1"/>
            <rect x={x-candleWidth/2} y={fullBottom-barHeight} width={candleWidth} height={barHeight} rx="1" opacity=".39"/>
          </g>;
        }):parts.map((group,k)=>{
          if(group.length===1)return <circle key={k} cx={xp(group[0][0])} cy={yp(group[0][1])} r="2.5" fill={color}/>;
          const d=group.map(([ts,v],i)=>(i?"L":"M")+xp(ts).toFixed(2)+" "+yp(v).toFixed(2)).join("");
          return <g key={k}><path d={d+" V"+bottom+" H"+xp(group[0][0])+"Z"} fill={"url(#area"+uid+")"}/>
            <path d={d} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round"/></g>
        })}
        <line x1={left} x2={right+5} y1={yp(last[1])} y2={yp(last[1])} stroke={color} opacity=".5" strokeDasharray="4 4"/>
        {!candles&&<><circle cx={right} cy={yp(last[1])} r="7" fill={color} opacity=".16"/>
        <circle cx={right} cy={yp(last[1])} r="3.4" fill={color}/></>}
        {candles&&<text x={w-6} y={fullBottom-4} textAnchor="end">成交额</text>}
        <rect x={right+6} y={yp(last[1])-11} width={w-right-7} height="22" rx="5" fill={color}/>
        <text x={(right+w)/2+2} y={yp(last[1])+4} textAnchor="middle" className="last-label">{axis(last[1])}</text>
        {current&&<g>
          <path d={"M"+xp(current[0])+" "+top+"V"+bottom+"M"+left+" "+yp(current[1])+"H"+right} fill="none" stroke="#aabed0" strokeDasharray="3 4" opacity=".8"/>
          <circle cx={xp(current[0])} cy={yp(current[1])} r="4.5" fill={color} stroke="#0c141d" strokeWidth={2}/>
          <g transform={"translate("+Math.min(w-151,Math.max(1,xp(current[0])+(xp(current[0])>w/2?-157:12)))+" "+(candle?Math.max(0,Math.min(fullBottom-131,yp(current[1])-60)):Math.min(bottom-53,Math.max(0,yp(current[1])-58)))+")"}>
            <rect width="146" height={candle?130:50} rx="7" fill="#1e2b3a" stroke="#384859"/>
            <text x="11" y="18" className="tip-time">{daily?day(current[0])+" UTC 收盘":clock(current[0],true,true)}</text>
            {candle?["开盘","最高","最低","收盘","成交额"].map((label,i)=><g key={label}>
              <text x="11" y={40+i*20}>{label}</text>
              <text x="136" y={40+i*20} textAnchor="end" className="candle-value">{i===4?compact(candle[5]):price(candle[i+1])}</text>
            </g>):<text x="11" y="38" className="tip-price">{axis(current[1])}</text>}
          </g></g>}
      </svg>}
  </div>
}
const ranges=[["30m",30],["2h",120],["24h",1440],["30d",0]] as const;
function MarketChart({s,pick}:Ops){
  const [range,setRange]=useState<number>(0);
  const [showCandle,setCandle]=useState(true);
  const q=s.quotes[s.selected],ok=fresh(s,q),h=s.history;
  const points=range?(h?.points??[]).filter(p=>p[0]>=s.now-range*60000):h?.daily??[];
  const hasBars=!range&&!!h?.candles?.length&&h.candles.length===points.length&&
    h.candles.every(([t,o,high,low,c,amount],i)=>t===points[i][0]&&c===points[i][1]&&
      [o,high,low,c,amount].every(valid)&&low>0&&low<=Math.min(o,c)&&high>=Math.max(o,c)&&amount>=0);
  const useBars=hasBars&&showCandle;
  const first=points[0]?.[1],last=points.at(-1)?.[1];
  const change=valid(last)&&valid(first)&&points.length>1?(last/first-1)*100:null;
  const gaps=range?points.filter(([t],i)=>i>0&&Math.floor(t/60000)-Math.floor(points[i-1][0]/60000)>1).length:0;
  return <section className="panel market-chart">
    <div className="ticker">
      <div className="instrument"><Coin symbol={s.selected}/><div>
        <h2>{clean(s.selected)}<span> / USDT</span></h2>
        <select className="compact-market" value={s.selected} aria-label="切换图表交易对" onChange={e=>pick(e.target.value)}>
          {s.symbols.map(symbol=><option key={symbol} value={symbol}>{clean(symbol)} / USDT</option>)}
        </select>
        <small>币安现货 · {q?(s.sources[s.selected]||"行情"):"等待报价"}</small></div>
      </div>
      <div className="quote"><strong className={ok?"":"dim"}>{price(q?.last)}</strong>
        {ok?<span className={tone(q.change_pct)}>{delta(q.change_pct)} <em>24h</em></span>:<span className="gold">{q?"报价已过期":"正在同步"}</span>}</div>
    </div>
    <div className="quote-meta">
      <div><label>买一价</label><b className={ok?"up":"dim"}>{price(q?.bid)}</b></div>
      <div><label>卖一价</label><b className={ok?"down":"dim"}>{price(q?.ask)}</b></div>
      <div><label>价差</label><b>{q?bp(q.ask/q.bid-1):"—"}</b></div>
      <div><label>24h 成交额 · USDT</label><b>{compact(q?.quote_volume)}</b></div>
    </div>
    <div className="period"><div><strong>{range?"分钟中间价":useBars?"日 K 线":"日线收盘价"}</strong><span className={tone(change)}>{delta(change)}</span></div>
      {hasBars&&<div className="segments kind-switch">
        <button onClick={()=>setCandle(true)} aria-label="查看日 K 线和成交额" aria-pressed={showCandle} title="日 K 线及成交额"><ChartCandlestick size={15}/></button>
        <button onClick={()=>setCandle(false)} aria-label="查看日收盘折线" aria-pressed={!showCandle} title="收盘价折线"><ChartNoAxesCombined size={15}/></button>
      </div>}
      <div className="segments">{ranges.map(([key,m])=><button key={key} aria-pressed={m===range} onClick={()=>setRange(m)}>{key}</button>)}</div>
    </div>
    <Plot key={s.selected+range} points={points} daily={!range} bars={useBars?h?.candles:undefined}/>
    <div className="chart-foot"><span>{s.history_error??(range?"本机实采 · "+points.length+" 点"+(gaps?" · "+gaps+" 处缺口":""):"币安已收盘日线 · "+points.length+" 天 · UTC")}</span>
      <span>{range?"盘口采样":"最后收盘"} {points.length?(range?clock(points.at(-1)?.[0],true):day(points.at(-1)![0])):"—"}</span></div>
  </section>;
}


function performance(b:Book){return valid(b.nav)?b.nav-10000:null;}
// The internal cash baseline is used for strategy P&L only. A Demo wallet
// balance must always come from an authenticated spot account reconciliation.
function spotAvailable(s:Snap){
  const a=s.account;
  return a.connected && a.ready && !a.unresolved && valid(s.checked_at) ? cash(a.free) : "—";
}
function ledgerNote(s:Snap, key:Key,b:Book){
  if(key==="demo"&&!s.account.connected)return "连接模拟账户后查看官方回报";
  if(b.uncertain)return "存在未确认委托，等待对账";
  if(b.unpriced?.length)return "费用未折算 · "+b.unpriced.join(" / ");
  if(b.stale)return "报价过期，暂不估值";
  if(b.missed?.length)return "入场超时，未补发 · "+b.missed.map(clean).join("、");
  if(s.local_note[key])return s.local_note[key];
  if(!valid(b.nav))return "等待首次策略决策";
  return Object.keys(b.inventory??{}).length+" 个持仓  ·  "+(b.count??0)+" 笔委托";
}
function Values({s,go,hide,toggle}:Ops){
  const ai=s.local["paper.ai"]??{},half=s.local["paper.half"]??{};
  const p=performance(ai),base=performance(half),edge=valid(p)&&valid(base)?p-base:null;
  const slots:[string,string,string,string,LucideIcon][]=[
    ["本地 AI 净值",num(ai.nav),ledgerNote(s,"paper.ai",ai),"",WalletCards],
    ["本地 AI 净收益",signed(p,3),valid(p)?delta(p/100,3)+" · 已计成交成本":"等待有效估值",tone(p),TrendingUp],
    ["相对固定半仓",signed(edge,3),valid(base)?"半仓收益 "+signed(base,3):"等待基准估值",tone(edge),Layers3],
    ["本地 AI 最大回撤",pct(ai.drawdown,3),ai.gaps?"按可用估值 · "+ai.gaps+" 处间断":"按每分钟有效估值",ai.drawdown?"down":"",Activity],
  ];
  return <section className="panel metrics">{slots.map(([label,value,note,color,Icon],i)=><article key={label}>
    <div><Icon size={15}/>{label}{i===0&&<button className="icon-btn" title={hide?"显示金额":"隐藏金额"} aria-label={hide?"显示金额":"隐藏金额"} onClick={toggle}>{hide?<EyeOff size={14}/>:<Eye size={14}/>}</button>}</div>
    <button className={"metric-number "+(hide?"":color)} onClick={()=>go("ledger",i===2?"paper.half":"paper.ai")} title={i===2?"查看固定半仓账本":"查看本地 AI 账本"}>
      {hide?"••••••":value}{i!==3&&<small>USDT</small>}
    </button>
    <small title={hide?"已隐藏":note}>{hide?"金额已隐藏":note}</small>
  </article>)}</section>;
}
function signalText(s:Snap){
  const book=s.local["paper.ai"]??{}, reason=Object.entries(book.reasons??{}), pos=Object.keys(book.inventory??{});
  const eligible=Object.values(s.weekly.targets??{}).filter(x=>x>0).length;
  if (s.fault) return ["已暂停",s.fault,"gold"];
  if (s.local_note["paper.ai"])return ["等待核验",s.local_note["paper.ai"],"gold"];
  if (pos.length)return ["持有 "+pos.map(clean).join("、"),"本地持仓到期 "+clock(book.deadline,true)+"，到期后复核盘口。","up"];
  if (!s.weekly.decision)return ["正在校验",s.learning,""];
  if (reason.length)return ["保持观望",clean(reason[0][0])+" · "+reason[0][1]+(reason.length>1?" 等 "+reason.length+" 项":""),"gold"];
  if (!eligible)return ["保持观望","当日周模型没有选出入场候选。","gold"];
  return ["等待执行核验",eligible+" 个候选，等待合规报价与成本检查。",""];
}
// Match the weekly gate: both independent return estimates must exceed the current round trip.
function costGap(s:Snap,symbol:string){
  const y=s.weekly.values?.weekly_return?.[symbol],cost=s.indicative_cost?.[symbol];
  if(!valid(y?.[0])||!valid(y?.[2])||!valid(cost)||cost<=0||!fresh(s,s.quotes[symbol]))return;
  const estimate=Math.min(y[0],y[2]);
  return {estimate,cost,margin:estimate-cost};
}
function SignalBox({s,go}:Ops){
  const r=s.tape.rows[s.selected],ok=freshSignal(s,r), pred=ok&&valid(r.predicted)?r.predicted*100:null;
  const [title,reason,style]=signalText(s);
  const model=s.weekly;
  const candidates=Object.keys(model.targets??{}).filter(sym=>Number(model.targets?.[sym])>0);
  const candidate=candidates.includes(s.selected)?s.selected:candidates.length===1?candidates[0]:undefined;
  const gap=candidate&&costGap(s,candidate);
  return <div className="panel signal">
    <Head icon={BrainCircuit} side={<button className="link" onClick={()=>go("model")}>详情 <ChevronRight size={14}/></button>}>AI 决策</Head>
    <div className="signal-primary">
      <div className="pair"><span>周模型 · 本地模拟</span>{model.device&&<Pill kind="purple"><Cpu size={11}/>{model.device.startsWith("cuda")?"GPU":"CPU"}</Pill>}</div>
      <strong className={"verdict "+style}>{title}</strong>
      <p>{reason}</p>
      {gap&&candidate&&<button className="edge-check" onClick={()=>go("model")} title="按当前公开盘口估算。取两项预测中较低的一项，点击查看计算依据。">
        <span><span>{clean(candidate)} 周预测</span><span>当前往返成本</span></span>
        <span><b>{pct(gap.estimate,3)}</b><b>{pct(gap.cost,3)}</b></span>
        <span className="cost-meter" aria-hidden><i style={{width:Math.max(0,Math.min(100,100*gap.estimate/gap.cost))+"%",background:gap.margin>0?"var(--mint)":"var(--gold)"}}/></span>
      </button>}
    </div>
    <div className="short-box"><div className="pair"><span>{clean(s.selected)} · 未来 5 分钟</span>
      <strong className={tone(pred)}>{valid(pred)?delta(pred,3):r&&!ok?"已到期":"积累样本"}</strong></div>
      <div className="micro-copy">{ok&&valid(pred)?clock(r.time)+" 预测 · ":""}仅观察学习，不触发委托</div>
      <div className="short-stats">
        <div><small>24h 已评分</small><strong>{num(s.history?.evaluated,0)}</strong></div>
        <div title={"仅计算预测、实际变化均非零的 "+num(s.history?.directions,0)+" 项"}><small>方向命中率</small><strong>{pct(s.history?.hit,1)}</strong></div>
      </div>
    </div>
  </div>
}
function NextAction({s,act}:Ops){
  const a=s.account;
  const key:Action=s.armed?"pause":!a.connected?"connect":!a.ready||a.unresolved?"sync":!a.tested?"test":"arm";
  const Icon={pause:Pause,connect:Link2,sync:RefreshCw,test:ShieldCheck,arm:Play}[key];
  const text={pause:"暂停官方模拟",connect:"连接模拟账户",sync:"重新核对账户",test:"验证委托 · 不成交",arm:"启动官方模拟"}[key];
  return <button className={"btn primary "+(s.armed?"warn":"")} disabled={!s.armed&&(s.busy||s.loading||!s.clock.verified||!!s.fault)} onClick={()=>act(key)} data-action={key}>
    <Icon size={16}/>{s.busy&&!s.armed?"正在核对…":text}</button>;
}
function demoActivity(s:Snap) {
  const b=s.book, reasons=Object.entries(b.reasons??{}), holdings=Object.keys(b.inventory??{});
  if(!s.armed)return s.demo_note;
  if(b.uncertain)return "等待委托对账";
  if(!executionCurrent(s))return s.demo_service?.phase==="starting"?"正在核验首次执行状态":"执行状态待核验，请检查最近执行时间";
  if(holdings.length)return "持有 "+holdings.map(clean).join("、")+" · 到期 "+clock(b.deadline,true);
  if(reasons.length)return "观望 · "+clean(reasons[0][0])+" "+reasons[0][1];
  if(b.missed?.length)return "入场窗口已过，未补发";
  return b.deadline?"本周期无入场 · 下次检查 "+clock(b.deadline,true):"正在核验模型与报价";
}
function AccountBox(props:Ops){
  const {s,go,privateHide:hide,togglePrivate}=props,a=s.account;
  return <div className="panel connection">
    <div className="panel-head"><h2><Binance/>币安模拟盘</h2><Pill kind={a.connected&&a.ready&&!a.unresolved&&(s.armed?executionCurrent(s):s.demo_service?.phase!=="paused")?"green":"amber"}>{status(s)}</Pill></div>
    {a.connected?<><div className="pair"><span>可用 USDT</span><strong><button className="private-funds" onClick={togglePrivate} aria-label="显示或隐藏模拟余额">{hide?"••••••":spotAvailable(s)}{hide?<EyeOff size={13}/>:<Eye size={13}/>}</button></strong></div>
      <div className="pair"><span>官方策略净收益</span><strong className={hide?"":tone(performance(s.book))}>{hide?"••••••":signed(performance(s.book),3)+" USDT"}</strong></div></>:<p>连接币安现货 Demo，单独查看交易所回报与模拟资金。</p>}
    <div className="status-copy">{s.armed?demoActivity(s):a.connected&&a.ready&&!a.unresolved&&s.demo_service?.phase!=="paused"?"自动执行已关闭":s.demo_note}</div>
    <div className="action-row"><NextAction {...props}/><button className="btn squircle" onClick={()=>go("account")} title="模拟账户设置" aria-label="模拟账户设置"><ChevronRight size={17}/></button></div>
  </div>
}
function Overview(props:Ops){
  return <div className="overview">
    <Values {...props}/>
    <div className="stage"><Watch {...props}/><MarketChart {...props}/><div className="sidebar"><SignalBox {...props}/><AccountBox {...props}/></div></div>
    <div className="panel recent"><Head icon={History} side={<button className="link" onClick={()=>props.go("ledger")}>查看账本 <ChevronRight size={15}/></button>}>最近委托</Head>
      <TradeTable {...props} limit={5}/></div>
  </div>;
}
const statusLabels:Dict<string>={FILLED:"已成交",CANCELED:"已撤销",EXPIRED:"已过期",EXPIRED_IN_MATCH:"撮合时过期",REJECTED:"已拒绝",PARTIALLY_FILLED:"部分成交",
  PENDING:"待确认",NEW:"已提交",UNKNOWN:"待核对",SENDING:"发送中",INTENT:"待核对"};
function TradeTable({s,hide:localHide,privateHide,pick,go,scope,limit=24}:Ops&{scope?:Key;limit?:number}){
  const rows=(Object.keys(ledgerNames) as Key[]).filter(k=>!scope||scope===k).flatMap(k=>
    (s.trades[k]??[]).map(t=>({...t,k}))).sort((a,b)=>b.ts-a.ts).slice(0,limit);
  const [expanded,setExpanded]=useState("");
  if(!rows.length)return <Empty>{scope==="demo"&&!s.account.connected?"连接后查看本策略的官方模拟订单":"当前账本还没有委托，符合条件时会显示在这里。"}</Empty>;
  return <div className="trade-wrap"><table className="trade-table"><thead><tr>
    {["本机时间","账本","交易对","方向","成交均价","成交额 · USDT","手续费","状态",""].map(c=><th key={c}>{c}</th>)}
  </tr></thead><tbody>{rows.map((t,i)=>{
    const id=t.ts+t.k+t.sym+t.side+i;
    const hide=t.k==="demo"?privateHide:localHide;
    const fees=Object.entries(t.fees??{}).map(([asset,v])=>num(+v,8,2)+" "+asset).join(" · ");
    const amount=t.amount!=null?Number(t.amount):null;
    const filled=valid(amount)&&amount>0&&Number(t.qty)>0;
    const state=(t.status==="EXPIRED"||t.status==="CANCELED")&&filled?"部分成交，余量已终止":statusLabels[t.status]??"待核对";
    return <React.Fragment key={id}><tr className={expanded===id?"expanded":""}>
      <td>{clock(t.ts,true,true)}</td><td>{ledgerNames[t.k]}</td><td><button className="sym-link" onClick={()=>{pick(t.sym);go("overview")}}>{clean(t.sym)}<span>/USDT</span></button></td>
      <td><span className={t.side==="BUY"?"up":"down"}>{t.side==="BUY"?"买入":"卖出"}</span></td>
      <td>{hide?"••••":filled?price(amount!/Number(t.qty)):"—"}</td><td>{hide?"••••":num(amount,4)}</td>
      <td>{hide?"••••":fees||(filled?"0":"—")}</td><td><Pill kind={t.status==="FILLED"?"green":"amber"}>{state}</Pill></td>
      <td><button className="icon-btn" aria-label="查看委托详情" aria-expanded={expanded===id} onClick={()=>setExpanded(expanded===id?"":id)}><ChevronDown size={15}/></button></td>
    </tr>{expanded===id&&<tr><td colSpan={9} className="trade-detail">
      {hide?"金额已隐藏":<><span>委托价　{price(+t.px)}</span><span>成交数量　{t.qty!=null?num(+t.qty,8,0):"—"}</span>
        <span>参考报价　{t.ref?price(+t.ref):"—"}</span><span>滑点金额　{cash(t.slip,5)} {t.slip!=null?"USDT":""}</span></>}
      <span>{t.k==="demo"?"以交易所回报为准":"本地模拟 · 滑点已含在成交价内"}</span></td></tr>}</React.Fragment>})}</tbody></table></div>;
}


function PageTitle({title,note,children}:{title:string;note:string;children?:ReactNode}){
  return <header className="page-title"><div><h1>{title}</h1><p>{note}</p></div>{children}</header>
}
function LedgerPage(props:Ops&{initialScope?:Key}){
  const {s}=props, [scope,setScope]=useState<Key>(()=>props.initialScope??(s.armed?"demo":"paper.ai"));
  const hide=scope==="demo"?props.privateHide:props.hide, toggle=scope==="demo"?props.togglePrivate:props.toggle;
  const b=(scope==="demo"?s.book:s.local[scope])??{};
  const qty=Object.entries(b.inventory??{}),pnl=performance(b);
  return <div className="page">
    <PageTitle title="资产与成交" note={scope==="demo"?"仅统计本策略的官方模拟回报。委托状态、成交量和手续费以币安 Demo 返回为准。":"本地入场按卖一价，退出按买一价。每边另计 0.10% 手续费与 0.15% 滑点。"}>
      <button className="btn" onClick={toggle}>{hide?<Eye size={15}/>:<EyeOff size={15}/>}{hide?"显示金额":"隐藏金额"}</button>
    </PageTitle>
    <div className="ledger-choices">{(Object.keys(ledgerNames) as Key[]).map(k=>{
      const book=(k==="demo"?s.book:s.local[k])??{}, p=performance(book), hide=k==="demo"?props.privateHide:props.hide;
      return <button className="panel ledger-choice" key={k} aria-pressed={scope===k} onClick={()=>setScope(k)}>
        <div><strong>{k==="demo"?<Binance/>:k==="paper.ai"?<BrainCircuit size={17}/>:<Layers3 size={17}/>}{ledgerNames[k]}</strong>
        <Pill kind={k==="demo"?"amber":""}>{k==="demo"?"交易所账户":"本地模拟"}</Pill></div>
        <div><span className="ledger-amount">{hide?"••••••":k==="demo"?spotAvailable(s):num(book.nav)} <em>USDT</em></span>
          {k==="demo"?<small>现货可用</small>:<span className={hide?"":tone(p)}>{hide?"":signed(p,3)}</span>}</div>
        <p>{k==="demo"&&s.account.connected&&(!s.account.ready||s.account.unresolved)?"请重新核对模拟账户":ledgerNote(s,k,book)}</p>
      </button>})}
    </div>
    <div className="two ledger-layout">
      {scope==="demo"?<section className="panel details demo-wallet">
        <Head icon={WalletCards} side={<small>最近核对　{clock(s.checked_at,true,true)}</small>}>模拟现货账户</Head>
        <div className="balance">
          <span>可用 USDT</span>
          <strong>{hide?"••••••":spotAvailable(s)}</strong>
          <small>{s.account.connected?"仅含币安 Demo 返回的可用 USDT，不含 USDC 或其他资产":"连接币安 Demo 后查看交易所余额"}</small>
        </div>
        <div className="stat-trio"><span>单笔上限 · USDT<b>75</b></span><span>建仓上限 · USDT<b>800</b></span><span>账户挂单<b>{s.account.open??"—"}</b></span></div>
        <div className="info-box"><Info size={16}/>模拟账户重置不会计入策略收益。本策略仅按自身成交、费用与持仓估值计算损益。</div>
      </section>:<div className="panel ledger-plot"><Head icon={Activity} side={<small>策略账本 · {ledgerNames[scope]}</small>}>净值记录</Head>
        {hide?<Empty>净值已隐藏</Empty>:<Plot points={b.equity??[]} nav/>}
        <div className="chart-foot">最近 180 个有效分钟估值 · 缺测不补线<span>初始 10,000 USDT</span></div>
      </div>}
      <section className="panel details"><Head icon={scope==="demo"?Activity:WalletCards}>{scope==="demo"?"本策略损益与持仓":"策略资金"}</Head>
        {scope==="demo"?<Pair label="模拟账户状态">{status(s)}</Pair>:<Pair label="可用现金">{hide?"••••":cash(b.cash)} USDT</Pair>}
        <Pair label="累计净收益"><span className={hide?"":tone(pnl)}>{hide?"••••":signed(pnl,4)}</span></Pair>
        <Pair label="USDT 手续费">{hide?"••••":cash(b.fee,5)}</Pair>
        {!hide&&Object.entries(b.other_fees??{}).map(([name,v])=><Pair key={name} label={name+" 手续费"}>{num(+v,8,0)}</Pair>)}
        <Pair label="待确认委托">{b.uncertain??"—"}</Pair>
        <Pair label="周期截止">{clock(b.deadline,true)}</Pair>
        <hr/><div className="pair"><span>持仓</span><strong>{qty.length||"无持仓"}</strong></div>
        {qty.map(([sym,qty])=><Pair label={clean(sym)} key={sym}>{hide?"••••":num(+qty,8,0)}</Pair>)}
      </section>
    </div>
    <section className="panel recent"><Head icon={History} side={<small>最近 24 笔 · 点击右侧展开</small>}>委托与成交</Head><TradeTable {...props} scope={scope} key={scope}/></section>
  </div>
}
function QuoteStudy({f}:{f:Feedback}){
  const status={collecting:"采集中",complete:"已结束",interrupted:"已中断",stale:"更新中断"}[f.phase];
  const error=[["原预测",f.raw],["校准预测",f.calibrated],["价格不变",f.flat]] as const;
  const scale=Math.max(...error.map(([,n])=>n??0));
  return <section className="panel study">
    <Head icon={ChartNoAxesCombined} side={<Pill kind={f.phase==="collecting"?"purple":""}>{status}</Pill>}>币安 Demo 报价复核</Head>
    <div className="study-grid">
      <div><small>同一批 5 分钟预测 · 误差越小越好</small>
        {error.map(([label,n])=><div className="study-bar" key={label}>
          <span>{label}</span><i><b style={{width:(valid(n)&&scale?n/scale*100:0)+"%"}}/></i><strong>{bp(n)}</strong>
        </div>)}
      </div>
      <div><small>{clock(f.start,true)} 至 {clock(f.ts,true)} · 本次观察</small>
        <Pair label="已评分 / 用于校准">{num(f.scored,0)} / {num(f.trained,0)}</Pair>
        <Pair label="可估算成本 / 超过入场门槛">{num(f.capable,0)} / {num(f.signals,0)}</Pair>
        <Pair label={f.phase==="collecting"?"待到期 / 缺测":"未结算 / 缺测"}>{num(f.pending,0)} / {num(f.missed,0)}</Pair>
      </div>
    </div>
    <div className="cost-note">{!f.scored?"还没有到期的配对报价。":f.signals?
      "过门槛后按双边报价估算，扣费和滑点后为正的有 "+num(f.profitable,0)+" 条。":"校准预测暂未覆盖双边成本。"}
      仅用于评估预测，不会发单。实际成交请看「资产与成交」。</div>
  </section>
}
function ModelPage({s,pick,go}:Ops){
  const {totals:t,evaluation:e}=s.tape, w=s.weekly, m=s.learned;
  const targets=Object.entries(w.targets??{}).filter(([,n])=>n>0);
  const diff=valid(e.flat_mae)&&valid(e.mae)?e.flat_mae-e.mae:null;
  return <div className="page">
    <PageTitle title="模型学习" note="短周期预测只做验证。周模型使用已收盘数据，只有到期的结果才能参与后续学习。">
      <Pill kind="purple"><BrainCircuit size={13}/>研究阶段 · 盈利待验证</Pill>
    </PageTitle>
    <div className="two">
      <section className="panel details">
        <Head icon={Waves} side={<Pill kind={t.pending?"green":""}>CPU · {t.pending?"追踪中":"等待样本"}</Pill>}>5 分钟预测</Head>
        <div className="model-score"><strong>{bp(e.mae)}</strong><span>平均绝对误差 · 越低越好</span></div>
        <Pair label="价格不变基准">{bp(e.flat_mae)}</Pair>
        <Pair label="相对基准"><span className={tone(diff)}>{valid(diff)?(diff<0?"多误差 ":diff>0?"少误差 ":"持平 ")+bp(Math.abs(diff)):"等待配对"}</span></Pair>
        <Pair label="方向命中率 / 非零配对">{pct(e.hit,1)}　/　{num(e.nonzero,0)}</Pair>
        <div className="stat-trio"><span>已学习<b>{num(t.scored,0)}</b></span><span>待到期<b>{num(t.pending,0)}</b></span><span>已缺测<b>{num(t.missed,0)}</b></span></div>
        <p>最近 {num(e.n,0)} 个有效事前预测，1 bp = 0.01%。冷启动样本用于学习，不计预测成绩。</p>
      </section>
      <section className="panel details">
        <Head icon={Cpu} side={<Pill kind="purple">{w.device?.startsWith("cuda")?"GPU · CUDA":w.device||"核验中"}</Pill>}>周收益与下探风险</Head>
        <div className="model-score"><strong>{w.weekly??"等待载入"}</strong><span>周版本 · UTC</span></div>
        <Pair label="当日评分">{w.decision??s.learning}</Pair>
        <Pair label="特征截止日">{w.cutoff??"—"}</Pair>
        <Pair label="本次可复盘日">{w.outcome??"—"}</Pair>
        <div className="stat-trio"><span>版本总数<b>{num(m.trained,0)}</b></span><span>到期复盘<b>{num(m.reviewed,0)}</b></span><span>目标币种<b>{num(m.eligible,0)}</b></span></div>
        <p>每周更新权重，每日重新评分。预测覆盖双边费用、滑点及价差，且单币预计下探损失不超过 10 USDT，才可入选。</p>
      </section>
    </div>
    {s.feedback&&<QuoteStudy f={s.feedback}/>}
    <div className="panel recent"><Head icon={ListFilter} side={<small>校正前 / 校正后 · 非收益承诺</small>}>周模型候选与过滤</Head>
      {!targets.length?<Empty>{w.decision?"今日没有候选标的":s.learning}</Empty>:
        <div className="trade-wrap"><table><thead><tr>{["币种","目标 USDT","预测周收益","预测下探幅度","当前往返成本¹","预测减成本¹","本地周期状态"].map(x=><th key={x}>{x}</th>)}</tr></thead>
          <tbody>{targets.map(([sym,value])=>{
            const y=w.values?.weekly_return?.[sym],a=w.values?.adverse?.[sym],b=s.local["paper.ai"],gap=costGap(s,sym);
            return <tr key={sym}><td><button className="sym-link" onClick={()=>{pick(sym);go("overview")}}>{clean(sym)}</button></td><td>{num(value)}</td>
              <td>{pct(y?.[0],3)} / {pct(y?.[2],3)}</td><td>{pct(a?.[0])} / {pct(a?.[2])}</td><td>{pct(s.indicative_cost?.[sym],3)}</td>
              <td className={"edge-value "+tone(gap?.margin)}>{gap?bp(gap.margin):"—"}</td><td>{b?.reasons?.[sym]??(b?.inventory?.[sym]?"已有持仓":"未入场")}</td></tr>
          })}</tbody></table></div>}
      {!!targets.length&&<p className="cost-note">¹ 两项周预测取较低值，减去当前公开盘口往返成本，1 bp = 0.01%。成本含价差、每边 0.10% 费用和 0.15% 滑点。此处仅作估算，官方模拟另核对费率和盘口。</p>}
    </div>
    <div className="panel recent"><Head icon={Activity} side={<small>{s.tape_note}</small>}>短周期观察</Head>
      <div className="trade-wrap"><table><thead><tr>{["交易对","最新预测时间","预测 5 分钟变化","已学习样本","报价来源","状态"].map(t=><th key={t}>{t}</th>)}</tr></thead>
      <tbody>{s.symbols.map(sym=>{
        const r=s.tape.rows[sym], p=freshSignal(s,r)&&valid(r.predicted)?r.predicted*100:null;
        return <tr key={sym}><td><button className="sym-link" onClick={()=>{pick(sym);go("overview")}}>{clean(sym)}<span>/USDT</span></button></td>
          <td>{clock(r?.time,true,true)}</td><td className={tone(p)}>{delta(p,4)}</td><td>{num(r?.trained,0)}</td>
          <td>{s.sources[sym]??"—"}</td><td>{!fresh(s,s.quotes[sym])?"等待新报价":!r?"等待采样":!freshSignal(s,r)?"已到期":valid(p)?"等待验证":"冷启动"}</td></tr>
      })}</tbody></table></div></div>
  </div>
}
// This is a nominal funding hint only. The executor always checks the rounded amount and fees.
function fundingHint(s:Snap){
  const a=s.account;
  if(!a.connected||!a.ready||a.unresolved||a.free==null||!/^\d+(?:\.\d+)?$/.test(a.free))return "";
  const available=Number(a.free);
  if(!Number.isFinite(available))return "";
  if(available<25)return "Demo 可用 USDT 低于策略最小档 25 USDT，买入资金不足。";
  const tickets=Object.values(s.weekly.targets??{}).filter(n=>valid(n)&&n>0);
  const minimum=Math.min(...tickets);
  return tickets.length&&available<minimum?"Demo 可用 USDT 低于今日最小目标 "+num(minimum,0)+" USDT。":"";
}
function AccountPage(props:Ops){
  const {s,act,privateHide:hide,togglePrivate:toggle}=props,a=s.account;
  const good=a.connected&&a.ready&&!a.unresolved;
  const funding=fundingHint(s);
  const steps:[string,string,boolean][]=[
    ["连接模拟账户","核对现货权限、余额及未成交委托",good],
    ["验证委托","调用官方测试端点，不进入撮合",good&&a.tested],
    ["启用模拟执行","通过独立风控后才向 Demo 发送委托",executionCurrent(s)],
  ];
  return <div className="page">
    <PageTitle title="模拟账户" note="仅限币安现货 Demo。收至托盘可继续运行，退出后需重新连接。">
      <button className="btn" onClick={()=>act("manage")}>官方模拟密钥管理 <ExternalLink size={14}/></button>
    </PageTitle>
    <div className="two account-layout">
      <div className="panel details account-panel">
        <div className="panel-head"><h2><Binance/>Binance · 现货模拟</h2><Pill kind={good&&(s.armed?executionCurrent(s):s.demo_service?.phase!=="paused")?"green":"amber"}>{status(s)}</Pill></div>
        <div className="balance">
          <span>账户可用 USDT<button className="icon-btn" onClick={toggle} aria-label="显示或隐藏模拟余额">{hide?<EyeOff size={15}/>:<Eye size={15}/>}</button></span>
          <strong>{hide?"••••••":spotAvailable(s)}</strong>
          <small>最近成功核对　{clock(s.checked_at,true,true)}</small></div>
        <Pair label="未成交委托">{a.open??"—"}</Pair>
        <Pair label="未确认回报">{a.unresolved??"—"}</Pair>
        <Pair label="官方自动执行"><span className={executionCurrent(s)?"up":""}>{s.armed?runningLabel(s):s.demo_service?.phase==="paused"?"已暂停":"已关闭"}</span></Pair>
        <Pair label="最近执行检查">{clock(s.demo_service?.last_step,true,true)}</Pair>
        {funding&&<div className="funding-note">
          <strong><CircleAlert size={15}/>模拟买入资金不足</strong>
          <p>验证委托通过只代表请求合规。请检查币安 Demo 现货里的虚拟 USDT，预留手续费。无需存入真钱。行情和学习会继续。</p>
        </div>}
        <div className="action-row">{a.connected?
          <><button className="btn" disabled={s.busy||s.armed||!s.clock.verified} onClick={()=>act("sync")}><RefreshCw size={15}/>核对账户</button>
          <button className="btn" disabled={s.busy||s.armed} onClick={()=>act("disconnect")}><Unplug size={15}/>断开连接</button></>:
          <span className="micro-copy"><LockKeyhole size={14}/> 仅本机内存保留密钥，退出后需重连。</span>}</div>
      </div>
      <section className="panel details steps">
        <Head icon={ShieldCheck}>执行检查</Head>
        {steps.map(([label,desc,done],i)=><div className={"step "+(done?"done":"")} key={label}><i>{done?<Check size={15}/>:i+1}</i><div><b>{label}</b><p>{desc}</p></div></div>)}
        <div className="info-box"><Info size={16}/>{demoActivity(s)}</div>
        <NextAction {...props}/>
      </section>
    </div>
    <div className="two">
      <div className="panel details"><Head icon={LockKeyhole}>执行边界</Head>
        <Pair label="固定模拟域名">demo-api.binance.com</Pair>
        <Pair label="每笔买入上限">75 USDT</Pair>
        <Pair label="建仓总上限">800 USDT</Pair>
        <Pair label="委托方式">现货 · 限价 IOC</Pair>
        <p>暂停只停止后续自动委托，已有仓位不会自动卖出。未确认订单必须先核对。</p>
      </div>
      <div className="panel details"><Head icon={Clock3}>连接与校时</Head>
        <Pair label="行情源">{["WebSocket","REST"].includes(s.feed)?s.feed:"正在同步"}</Pair>
        <Pair label="双源校时"><span className={s.clock.verified?"up":"gold"}>{s.clock.verified?"已通过":"待核验"}</span></Pair>
        <Pair label="应用内校正">{signed(s.clock.offset,0)} ms</Pair>
        <Pair label="上次校时">{clock(s.clock.at,true,true)}</Pair>
        <p>只校正本应用的时间。校时失效时暂停模拟账户请求，不调整 Windows 时钟。</p>
      </div>
    </div>
    <div className="panel details events"><Head icon={BellRing}>运行记录</Head>
      {s.messages.slice(0,12).map(([ts,text],i)=><div key={i}><time>{clock(ts,true,true)}</time><span>{text}</span></div>)}
      {!s.messages.length&&<Empty>暂无状态变更</Empty>}</div>
  </div>;
}


function App(){
  const [s,set]=useState<Snap|null>(null), [page,setPage]=useState<View>("overview");
  const [symbol,pick]=useState("BTCUSDT"),[hide,setHide]=useState(false),[privateHide,setPrivateHide]=useState(true),[error,setError]=useState("");
  const [message,notify]=useState("");
  const [visible,setVisible]=useState(()=>!document.hidden);
  const body=useRef<HTMLElement>(null);
  const [ledgerScope,setLedgerScope]=useState<Key|undefined>();
  const go=(p:View,scope?:Key)=>{setLedgerScope(scope);setPage(p);body.current?.scrollTo(0,0)};
  useEffect(()=>{
    const privacy=()=>{
      setVisible(!document.hidden);
      if(document.hidden){setPrivateHide(true);notify("");set(null)}
    };
    const keyboard=(e:KeyboardEvent)=>{
      if(!e.ctrlKey||e.shiftKey||e.altKey||!["1","2","3","4"].includes(e.key))return;
      e.preventDefault();go(nav[Number(e.key)-1].id);
    };
    document.addEventListener("visibilitychange",privacy);
    window.addEventListener("keydown",keyboard);
    return ()=>{document.removeEventListener("visibilitychange",privacy);window.removeEventListener("keydown",keyboard)};
  },[]);
  useEffect(()=>{if(!s?.account.connected)setPrivateHide(true)},[s?.account.connected]);
  useEffect(()=>{
    // Only the renderer sleeps. Market data, learning and simulation run in Python.
    if(!visible)return;
    let closed=false, timer=0, guard=0;
    const fail=()=>{if(!closed)setError("桌面数据通道中断，请重新打开工作台。")};
    function tick(){
      guard=window.setTimeout(fail,5500);
      getBridge().then(b=>b.read(symbol,raw=>{
        if(closed)return;
        window.clearTimeout(guard);
        try{
          const data=JSON.parse(raw);
          if(data.unavailable||!data.account||!data.symbols)throw new Error();
          set(data);setError("");
        }catch{fail()}
        timer=window.setTimeout(tick,800);
      })).catch(fail);
    }
    tick();
    return ()=>{closed=true;window.clearTimeout(guard);window.clearTimeout(timer)};
  },[symbol,visible]);
  useEffect(()=>{
    if(!message)return;
    const timer=setTimeout(()=>notify(""),4600);
    return ()=>clearTimeout(timer);
  },[message]);
  function act(a:Action){
    if(a==="tray")setPrivateHide(true);
    getBridge().then(b=>b.act(a,result=>{if(result)notify(result)})).catch(()=>notify("无法请求桌面服务"));
  }
  if(!s||error)return <main className="splash"><Brand/><div>{error||"正在载入实时模拟工作台…"}</div></main>;
  const connected=s.account.connected, freshCount=s.symbols.filter(sym=>fresh(s,s.quotes[sym])).length;
  const props={s,go,act,pick,hide,toggle:()=>setHide(v=>!v),privateHide,togglePrivate:()=>setPrivateHide(v=>!v)};
  const alert=s.fault||(s.loading?"正在向币安校时并检查本地数据…":!s.clock.verified?"交易所校时待核验，模拟账户请求已暂停。":
    !freshCount?(s.feed==="REST"||s.feed==="WebSocket"?"报价已过期，等待新的币安报价":s.feed):
    s.account.unresolved?"存在未确认的模拟委托，重新核对账户后才可启动。":
    s.armed&&!executionCurrent(s)&&s.demo_service?.phase!=="starting"?"官方模拟执行状态待核验。行情更新不能证明执行正常，请查看最近执行检查。":
    fundingHint(s));
  return <div className="desktop">
    <header className="bar">
      <Brand/>
      <nav aria-label="工作台导航">{nav.map(({id,title,icon:Icon},i)=><button aria-current={page===id?"page":undefined} key={id} title={title+" · Ctrl+"+(i+1)} onClick={()=>go(id)}><Icon size={16}/>{title}</button>)}</nav>
      <div className="bar-end">
        {s.armed?<button className="stop-shortcut" title="暂停模拟执行，已有仓位不会自动平仓" onClick={()=>act("pause")}><Pause size={14}/>暂停模拟</button>:
          <Pill kind="amber"><ShieldCheck size={14}/>仅模拟</Pill>}
        <span className="divider"/>
        <button className={"account-link "+(executionCurrent(s)?"active":"")} aria-label={"币安模拟账户 · "+status(s)} onClick={()=>go("account")}><Binance/><span>{s.armed?runningLabel(s):s.demo_service?.phase==="paused"?"模拟已暂停":connected?"币安 Demo 已连接":"连接币安 Demo"}</span><ChevronRight size={13}/></button>
        <button className="tray-button" aria-label="收至系统托盘" title="收至系统托盘继续运行 · 点击托盘图标可恢复" onClick={()=>act("tray")}><MonitorDown size={17}/></button></div>
    </header>
    {alert&&<div className="notice" role="status"><CircleAlert size={15}/><span>{alert}</span>
      <button onClick={()=>go("account")}>查看状态<ChevronRight size={13}/></button></div>}
    <main ref={body} className="desk-content"><div className="layout">
      {page==="overview"?<Overview {...props}/>:page==="ledger"?<LedgerPage {...props} initialScope={ledgerScope}/>:page==="model"?<ModelPage {...props}/>:<AccountPage {...props}/>}
    </div></main>
    <footer className="foot">
      <span className={freshCount?"up":"gold"}><i/>{freshCount?"币安 "+(["WebSocket","REST"].includes(s.feed)?s.feed:"行情"):"等待行情"}</span>
      <span>{freshCount}/{s.symbols.length} 报价有效</span>
      <span>{num(s.ticks,0)} 次更新</span>
      <span className="separator"/><span><Cpu size={13}/>{s.weekly.device?.startsWith("cuda")?"GPU · ":""}{s.learning}</span>
      <span><Clock3 size={12}/>{clock(s.now,false,true)} 本机时区</span>
    </footer>
    {message&&<div role="alert" className="toast"><Info size={15}/>{message}<button aria-label="关闭提示" onClick={()=>notify("")}><X size={15}/></button></div>}
  </div>;
}
createRoot(document.getElementById("root")!).render(<App/>);

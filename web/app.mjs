import {parseBudget} from "./allocator.mjs";
const $=id=>document.getElementById(id);
const fmt=new Intl.NumberFormat("ru-RU",{maximumFractionDigits:2});
const money=new Intl.NumberFormat("ru-RU",{style:"currency",currency:"RUB"});
const stamp=new Intl.DateTimeFormat("ru-RU",{timeZone:"Europe/Moscow",dateStyle:"short",timeStyle:"short"});
const mskDate=new Intl.DateTimeFormat("en-CA",{timeZone:"Europe/Moscow",year:"numeric",month:"2-digit",day:"2-digit"});
const dateKey=d=>{const p=Object.fromEntries(mskDate.formatToParts(d).map(x=>[x.type,x.value]));return [p.year,p.month,p.day].join("-");};
const dateLabel=s=>s && /^\d{4}-\d{2}-\d{2}$/.test(s)?s.split("-").reverse().join("."):"—";
const pct=n=>Number.isFinite(n)?(n>=0?"+":"")+fmt.format(n)+"%":"—";
const rub=n=>money.format(n);
const el=(tag,cls,text)=>{const a=document.createElement(tag);if(cls)a.className=cls;if(text!==undefined)a.textContent=text;return a;};
let report=null, showAll=false, worker=null, request=0;
function notice(message){$("notice").textContent=message||"";$("notice").hidden=!message;}
function status(text,kind=""){$("status").className="status "+kind;$("status").textContent=text;}
function stopCalc(){if(worker){worker.terminate();worker=null;}}
function validReport(d){return d&&typeof d==="object"&&Array.isArray(d.trade_candidates)&&d.predictions&&typeof d.predictions==="object"&&Number.isFinite(Date.parse(d.timestamp))&&typeof d.signal_date==="string";}
function checkFresh(){return report&&dateKey(new Date(report.timestamp))===dateKey(new Date());}
function canCalculate(){return checkFresh()&&!report.trade_plan_block&&report.trade_candidates.length>0;}
function renderStatus(){
  if(!report)return;
  const reasons=[];
  if(!checkFresh()) reasons.push("Отчёт не за сегодня по МСК. Расчёт лотов недоступен.");
  if(report.trade_plan_block) reasons.push(report.trade_plan_block);
  const age=(Date.now()-Date.parse(report.timestamp))/3600000;
  if(age>8&&checkFresh()) reasons.push("Отчёт сформирован более 8 часов назад.");
  if(report.missing_trade_metadata?.length) reasons.push("Нет данных о лотах: "+report.missing_trade_metadata.join(", ")+".");
  if(report.stock_refresh_failures?.length) reasons.push("Сбой обновления: "+report.stock_refresh_failures.join(", ")+".");
  status(report.trade_plan_block?"Заявки заблокированы":!checkFresh()?"Отчёт предыдущего дня":age>8?"Давно не обновлялся":"Последний отчёт",report.trade_plan_block||!checkFresh()||age>8?"warn":"");
  notice(reasons.join(" "));
  $("updated").textContent="Сформирован: "+stamp.format(new Date(report.timestamp))+" МСК";
  $("budget").disabled=!canCalculate();$("calculate").disabled=!canCalculate()||!!worker;
}
function renderCandidates(){
  const target=$("candidates");target.replaceChildren();
  if(report.trade_plan_block||!report.trade_candidates.length){target.append(el("p","muted",report.trade_plan_block?"Торговые заявки недоступны.":"Нет заявок по критериям стратегии."));return;}
  for(const item of report.trade_candidates){
    const row=el("article","candidate"),top=el("div","candidate-top"),name=el("div"),value=el("div","metric",pct(item.expected_order_return_pct));
    name.append(el("span","symbol",item.ticker),el("span","name",item.name));value.append(el("span","name","Оценка заявки"));top.append(name,value);
    const details=el("div","details");
    for(const [label,val] of [["Лимит за акцию",String(item.buy_limit).replace(".",",")+" ₽"],["В лоте",fmt.format(item.lot_size)+" шт."],["Стоимость лота",rub(Number(item.buy_limit)*item.lot_size)]]){
      const cell=el("div");cell.append(el("small",null,label),el("strong",null,val));details.append(cell);
    }
    row.append(top,details,el("p","muted","Медиана "+pct(item.median_growth_pct)+" · тейк "+pct(item.take_profit_pct)+" от цены исполнения"));target.append(row);
  }
}
function renderRanking(){
  const search=$("search").value.trim().toUpperCase();
  const ranking=Object.entries(report?.predictions||{}).filter(([ticker,n])=>ticker.includes(search)&&Number.isFinite(n)).sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0]));
  const target=$("ranking");target.replaceChildren();
  const list=showAll||search?ranking:ranking.slice(0,10);
  for(const [ticker,n] of list){const line=el("div","ranking-row");line.append(el("span","symbol",ticker),el("span","metric",pct(n)));target.append(line);}
  if(!list.length)target.append(el("p","muted","Нет совпадений."));
  $("more").hidden=!!search||ranking.length<=10;$("more").textContent=showAll?"Свернуть рейтинг":"Показать весь рейтинг ("+ranking.length+")";
}
function render(){
  $("signal").textContent=dateLabel(report.signal_date);$("count").textContent=Object.keys(report.predictions).length;
  $("candidate-count").textContent=report.trade_plan_block?0:report.trade_candidates.length;
  $("brent").textContent=dateLabel(report.brent_data_date);$("metadata").textContent=dateLabel(report.trade_metadata_date);
  $("strategy").textContent=report.strategy||"—";$("fee").textContent="Комиссия "+fmt.format(report.trade_fee_bps/100)+"%";
  $("horizon").textContent="Горизонт: "+(report.forecast_horizon_rows||14)+" наблюдений";
  $("run-link").hidden=!/^https:\/\/github\.com\/sammdog\/Stockan\/actions\/runs\/\d+$/.test(report.source_run_url||"");
  if(!$("run-link").hidden)$("run-link").href=report.source_run_url;
  $("search").disabled=false;renderStatus();renderCandidates();renderRanking();
}
async function loadReport(){
  const current=++request;stopCalc();$("allocation").replaceChildren();$("refresh").disabled=true;
  $("budget").disabled=true;$("calculate").disabled=true;status("Загрузка отчёта…");
  try{
    const response=await fetch("./report.json?t="+Date.now(),{cache:"no-store"});
    if(!response.ok)throw new Error("HTTP "+response.status);
    const data=await response.json();if(!validReport(data))throw new Error("Неверный формат отчёта");
    if(current!==request)return;report=data;render();
  }catch(e){
    if(current!==request)return;
    status("Не удалось обновить","bad");notice(report?"Показан предыдущий загруженный отчёт; расчёт лотов недоступен до обновления.":"Отчёт ещё не опубликован или нет связи. Попробуйте обновить позже.");
  }finally{if(current===request)$("refresh").disabled=false;}
}
function renderOrders(result){
  const area=$("allocation");area.replaceChildren();
  if(!result.orders.length)area.append(el("p","muted","Нет заявок, проходящих бюджет на целый лот."));
  for(const order of result.orders){
    const row=el("div","order"),top=el("div","order-top");top.append(el("strong",null,order.item.ticker),el("strong",null,rub(order.reserve/100)));
    row.append(top,el("p","muted",order.lots+" лот. ("+order.shares+" шт.) × "+order.item.buy_limit+" ₽ · с комиссией"));
    area.append(row);
  }
  const total=el("div","totals");
  for(const [label,val] of [["Свободный остаток",rub(result.remaining/100)],["Оценка заявок",rub(result.expectedRubles)]]){
    const cell=el("div");cell.append(el("small",null,label),el("strong",null,val));total.append(cell);
  }
  area.append(total);
  for(const item of result.skipped)area.append(el("p","muted",item.ticker+": лот "+rub(item.lotValue)+" превышает лимит "+rub(item.cap)+"."));
}
$("budget-form").addEventListener("submit",event=>{
  event.preventDefault();if(!canCalculate()||$("calculate").disabled)return;
  stopCalc();
  let budget;try{budget=parseBudget($("budget").value);}catch(e){$("allocation").replaceChildren(el("p","notice",e.message));return;}
  $("allocation").replaceChildren(el("p","muted","Рассчитываем целые лоты…"));$("calculate").disabled=true;
  const active=new Worker("./worker.mjs",{type:"module"});worker=active;
  active.onmessage=({data})=>{if(worker!==active)return;stopCalc();$("calculate").disabled=!canCalculate();if(data.error)$("allocation").replaceChildren(el("p","notice",data.error));else renderOrders(data.result);};
  active.onerror=()=>{if(worker!==active)return;stopCalc();$("calculate").disabled=!canCalculate();$("allocation").replaceChildren(el("p","notice","Не удалось рассчитать лоты."));};
  active.postMessage({report,budget});
});
$("budget").addEventListener("input",()=>{stopCalc();$("allocation").replaceChildren();$("calculate").disabled=!canCalculate();});
$("refresh").addEventListener("click",loadReport);$("search").addEventListener("input",renderRanking);
$("more").addEventListener("click",()=>{showAll=!showAll;renderRanking();});
document.addEventListener("visibilitychange",()=>{if(!document.hidden)loadReport();});
loadReport();

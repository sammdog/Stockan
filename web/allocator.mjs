/* Integer arithmetic port of replit_bot/main.py:allocate. All budget costs in kopecks. */
function decimal(value) {
  const match = String(value).match(/^([+-]?)(\d+)(?:\.(\d*))?(?:e([+-]?\d+))?$/i);
  if (!match) throw new Error("Некорректное число");
  const fraction = match[3] || "";
  const places = fraction.length - Number(match[4] || 0);
  if (!Number.isSafeInteger(places) || Math.abs(places) > 16) throw new Error("Некорректная точность числа");
  let n = BigInt(match[2] + fraction) * (match[1] === "-" ? -1n : 1n);
  if (places < 0) n *= 10n ** BigInt(-places);
  return {n, places: Math.max(0, places)};
}
function scale(d, places) { return d.n * 10n ** BigInt(places - d.places); }
function ceil(n, d) { return (n + d - 1n) / d; }
export function parseBudget(input) {
  const clean = String(input).trim().replace(/\s/g, "").replace(",", ".");
  if (!/^\d+(?:\.\d+)?$/.test(clean)) throw new Error("Введите положительную сумму в рублях.");
  const d = decimal(clean);
  const cents = d.n * 100n / (10n ** BigInt(d.places));
  if (d.n <= 0n || cents < 1n || d.n > 1000000000000n * 10n ** BigInt(d.places)) throw new Error("Введите сумму от 0,01 до 1 трлн ₽.");
  return Number(cents);
}
export function tickerCap(edge) { return edge >= 1 ? 2500 : edge >= 0.5 ? 2000 : 1500; }
export function allocate(report, budgetCents) {
  if (!Number.isSafeInteger(budgetCents) || budgetCents < 1 || budgetCents > 100000000000000) throw new Error("Некорректный бюджет");
  if (report.trade_plan_block) throw new Error("Торговый план заблокирован");
  const feeRaw = decimal(report.trade_fee_bps);
  if (feeRaw.n < 0n) throw new Error("Некорректная комиссия");
  const feeDen = 10000n * 10n ** BigInt(feeRaw.places);
  const fee = feeRaw.n;
  const items = report.trade_candidates.map(item => ({item, price: decimal(item.buy_limit), edge: decimal(item.expected_order_return_pct)}));
  const pricePlaces = Math.max(2, ...items.map(x=>x.price.places));
  const edgePlaces = Math.max(0, ...items.map(x=>x.edge.places));
  const unit = 10n ** BigInt(pricePlaces);
  const edgeUnit = 10n ** BigInt(edgePlaces);
  const budget = BigInt(budgetCents);
  const skipped = [];
  let frontier = new Map([[0, {score:0n, orders:[]}]]);
  for (const {item, price, edge} of items) {
    if (!Number.isSafeInteger(item.lot_size) || item.lot_size <= 0 || price.n <= 0n) throw new Error("Неверные параметры лота");
    if (edge.n <= 0n) continue;
    const edgeInt = scale(edge, edgePlaces);
    const lot = scale(price, pricePlaces) * BigInt(item.lot_size);
    const cap = edgeInt >= edgeUnit ? 2500n : 2n * edgeInt >= edgeUnit ? 2000n : 1500n;
    if (lot > cap * unit) { skipped.push({ticker:item.ticker, lotValue: Number(lot)/Number(unit), cap:Number(cap)}); continue; }
    const capLots = cap * unit / lot;
    const moneyLots = budget * unit * feeDen / (100n * lot * (feeDen + fee));
    const maxLots = Number(capLots < moneyLots ? capLots : moneyLots);
    if (!Number.isSafeInteger(maxLots) || maxLots > 1000000) throw new Error("Слишком много возможных лотов для браузерного расчёта");
    const options = new Map();
    for(let n=1;n<=maxLots;n++) {
      const notional = lot * BigInt(n);
      const charge = ceil(notional * fee * 100n, unit * feeDen);
      const reserve = Number(ceil(notional * 100n, unit) + charge);
      if (reserve <= budgetCents) options.set(reserve,{score:notional * edgeInt,order:{item,lots:n,shares:item.lot_size*n,reserve}});
    }
    const next = new Map(frontier);
    for(const [spent,state] of frontier) {
      for(const [reserve, option] of options) {
        const cost=spent+reserve, score=state.score+option.score;
        if(cost<=budgetCents && (!next.has(cost)||score>next.get(cost).score)) next.set(cost,{score,orders:[...state.orders,option.order]});
      }
    }
    frontier=new Map();
    let best=-1n;
    for(const [spent,state] of [...next].sort((a,b)=>a[0]-b[0])) {
      if(state.score>best) {frontier.set(spent,state);best=state.score;}
    }
  }
  const [spent,state]=[...frontier].at(-1);
  return {orders:state.orders, remaining:budgetCents-spent, skipped,
    expectedRubles:Number(state.score)/Number(unit*edgeUnit*100n)};
}

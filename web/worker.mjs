import {allocate} from "./allocator.mjs";
self.onmessage = ({data}) => {
  try { self.postMessage({result:allocate(data.report,data.budget)}); }
  catch(e) { self.postMessage({error:e.message || "Ошибка расчёта"}); }
};

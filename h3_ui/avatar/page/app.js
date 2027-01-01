import { initVirtualHostsManager } from "./virtual_hosts.js";

(() => {
  const {$, createToast, createClient} = globalThis.H3PageCommon;
  const API = "/avatar/api";
  const params = new URLSearchParams(window.location.search);
  const {request} = createClient(API);
  const {toast} = createToast();

  let bootData = null;
  const gpu = () => bootData?.gpu !== false;

  const vhManager = initVirtualHostsManager({
    apiBase: API,
    toast,
    isGpu: gpu,
    createOnOpen: params.get("create") === "1",
    createParams: params,
  });

  const boot = async () => {
    bootData = await request("GET", "/boot");
    if ($("workshop-pill")) $("workshop-pill").hidden = gpu();
    await vhManager.show();
  };

  boot().catch((err) => toast(err?.message || "Could not open Avatar Studio.", true));
})();

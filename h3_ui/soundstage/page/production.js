const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function fitRect(input) {
  const w = clamp(input.w, 5, 100), h = clamp(input.h, 5, 54);
  return {...input, preset: "custom", w, h, x: clamp(input.x, 0, 100-w), y: clamp(input.y, 10, 64-h)};
}

export function snapTime(time, rows, distance) {
  let best = time;
  for (const row of rows) for (const value of [row.start, row.end]) {
    if (Number.isFinite(value) && Math.abs(time-value) < distance) {
      best = value;
      distance = Math.abs(time-value);
    }
  }
  return best;
}

export function impact(project, selected, onlyChanges) {
  const locks = new Set(project.video?.protected_shots);
  const rows = (project.video?.plan?.rows || []).filter(r => selected.has(r.shot_id));
  const mutable = rows.filter(r => !locks.has(r.shot_id));
  return {
    locked: rows.length - mutable.length,
    images: mutable.filter(r => r.mode !== "motion" && (!onlyChanges || r.status !== "drawn")),
    videos: mutable.filter(r => r.video?.enabled && (!onlyChanges || r.video.state !== "ready" || !r.video_url || r.video_outdated)),
    models3d: mutable.filter(r => r.model3d?.enabled && (!onlyChanges || r.model3d.state !== "ready" || !r.model3d_url)),
    dependents: mutable.filter(r => r.image && (!onlyChanges || r.status !== "drawn")),
  };
}

export function takeCompare(h, takes, url, pause) {
  if (takes.length < 2) return null;
  const audio = h("audio", {controls:true, preload:"none", onplay:pause});
  const status = h("span", {class:"small muted"}, "Choose A or B to audition");
  let last = "";
  const controls = ["A","B"].map((side,i) => {
    const select = h("select", {"aria-label":"Take " + side}, takes.map((t,n) =>
      h("option", {value:t.id, selected:n === i}, "#" + (n+1) + (t.active ? " · Active" : "") + (t.score == null ? "" : " · " + t.score + "/100"))));
    const play = async () => {
      const offset = last && last !== side && !audio.paused ? audio.currentTime : 0;
      audio.src = url(select.value);
      audio.currentTime = offset;
      last = side;
      status.textContent = "Playing " + side;
      try { await audio.play(); } catch (error) {
        if (error.name !== "AbortError") status.textContent = "Take unavailable · " + error.message;
      }
    };
    return h("div", {class:"pt-row"},select,h("button",{type:"button",class:"btn btn-small",onclick:play},"Play " + side));
  });
  return h("details", {class:"pt-compare"}, h("summary", {}, "Compare takes"), ...controls, audio, status);
}

export function createProduction({state, h, $, api, named, seek, player, playback, flush, videoCall, editShot, drawImages, loadProject, navigate, toast, writerService}) {
  const dialog = $("pt-dialog"), body = $("pt-body"), note = $("pt-note");
  const project = () => state.project;
  const rows = () => project()?.video?.plan?.rows || [];
  const button = (text, fn, disabled=false, primary=false) => h("button", {type:"button", disabled,
    class:"btn btn-small" + (primary ? " btn-primary" : ""), onclick:async event => {
      const target = event.currentTarget;
      target.disabled = true;
      try { await fn(); } catch (err) { report(err.message); }
      finally { target.disabled = disabled; }
    }}, text);
  const group = (...children) => h("div", {class:"pt-row"}, ...children);
  const label = (text, control) => h("label", {class:"pt-field"}, text, control);
  const hint = text => h("p", {class:"muted small"}, text);
  const report = text => { if (dialog.open) note.textContent = text; else toast(text); };
  let epoch = 0, selected = new Set(), selectionOwner, clip, audition, tab;
  const media = () => body.querySelectorAll("audio,video");
  const stopMedia = () => media().forEach(m => m.pause());
  const busy = () => state.run?.active || state.writing || state.videoRun?.active || state.castRun?.active;
  const go = shot => { dialog.close(); navigate({screen:"illustrate", shot}); };
  function reset() {
    selected.clear();
    selectionOwner = "";
    clip = null;
    audition = false;
    if (dialog.open) dialog.close();
  }
  function range() {
    const end = project()?.result?.duration || 0;
    return clip ??= {start:0, end, loop:false, snap:true};
  }
  function mark(key) {
    const r = range(), time = player().currentTime;
    if (key === "i") r.start = Math.min(time, r.end - 1/24);
    else r.end = Math.min(project().result.duration, Math.max(time, r.start + 1/24));
    r.start = Math.max(0,r.start);
    paintRange();
    toast((key === "i" ? "In " : "Out ") + time.toFixed(3) + " s");
  }
  function paintRange() {
    if (!project()?.result) return;
    const r = range(), duration = project().result.duration;
    for (const el of document.querySelectorAll(".pt-span")) {
      el.style.left = (r.start / duration * 100) + "%";
      el.style.width = ((r.end-r.start) / duration * 100) + "%";
      el.hidden = !r.start && r.end === duration;
    }
    const btn = $("pt-range");
    if (btn) btn.textContent = audition ? "Stop range" : r.loop ? "Loop range" : "Range";
  }
  function monitor() {
    if (!audition || !clip) return;
    const p = player();
    if (p.currentTime >= clip.end || p.ended) {
      if (clip.loop) { p.currentTime = clip.start; if (p.paused) playback.play(); }
      else { audition = false; playback.pause(); p.currentTime = clip.end; paintRange(); }
    } else if (p.paused && !playback.requested()) { audition = false; paintRange(); }
  }
  function preview(start, end, loop) {
    if (!(end > start && start >= 0 && end <= project().result.duration + .001)) {
      report("Choose an end after the start, inside this mix."); return;
    }
    Object.assign(range(), {start, end, loop});
    dialog.close();
    seek(start, true);
    audition = true;
    paintRange();
  }
  function rangeEditor() {
    if (!project().result) return body.append(hint("Generate speech before setting an exact playback range."));
    const r = range(), dur = project().result.duration;
    const field = value => h("input", {type:"number", step:.001, min:0, max:dur, value:value.toFixed(3)});
    const a = field(r.start), b = field(r.end);
    const set = item => {
      if (!item) return;
      a.value = Math.max(0,item.start).toFixed(3);
      b.value = Math.min(dur,item.end).toFixed(3);
    };
    const loop = h("input", {type:"checkbox", checked:r.loop});
    const snap = h("input", {type:"checkbox", checked:r.snap, onchange:e=>r.snap=e.target.checked});
    body.append(h("h3", {}, "Preview a range"), group(label("In · seconds",a),label("Out · seconds",b),
      button("Current line",()=>set(project().result.lines[state.picked])),
      button("Current shot",()=>set(rows()[state.shotPick]),!rows().length || project().video?.timing_pending),
      button("Full mix",()=>set({start:0,end:dur}))),
      group(label("Loop",loop),label("Snap ruler to dialogue and cuts",snap),
        button("Preview range",()=>preview(+a.value,+b.value,loop.checked),false,true)),
      hint("I / O set in and out at the playhead. Shift + arrows steps one 24 fps frame. Ctrl + wheel zooms at the pointer. Middle-drag pans. Hold Alt while scrubbing to bypass snapping."));
  }
  function switchRange() {
    if (audition) { playback.pause(); audition = false; paintRange(); }
    else open("Range");
  }
  function snap(time, tolerance) {
    if (!range().snap) return time;
    return snapTime(time, [...(project()?.result?.lines || []), ...rows()], tolerance);
  }
  function placement(row) {
    const video = row?.video;
    if (!video?.enabled) return body.append(hint("Enable a video slot in the shot inspector first."));
    let rect = {...video.rect};
    const portrait = project().video.orientation === "portrait";
    const coords = h("output", {class:"num"});
    const handle = h("span", {class:"pt-grip",title:"Drag to resize"});
    const box = h("div", {class:"pt-box",tabindex:"0","aria-label":"Video position. Arrow keys move, Shift resizes."},
      row.video_url ? h("video",{src:row.video_url, muted:true, loop:true, autoplay:true, playsInline:true}) : "Planned video", handle);
    const canvas = h("div", {class:"pt-canvas" + (portrait ? " portrait" : "")},
      row.image ? h("img",{src:row.image, alt:"Shot background"}) : null, box,
      h("div",{class:"pt-safe"},"10% – 64%"));
    const paint = () => {
      const {x,y,w,h} = rect;
      Object.assign(box.style,{left:x+"%",top:y+"%",width:w+"%",height:h+"%",borderRadius:(rect.radius || 0)+"px"});
      const outside = rect.preset !== "full" && (y < 10 || y+h > 64.001);
      coords.textContent = [x,y,w,h].map(n=>Number(n).toFixed(1)+"%").join(" · ") + (outside ? " · Outside safe area" : "");
      box.classList.toggle("outside", outside);
    };
    function move(base, dx, dy, resize) {
      const w = clamp(base.w + (resize ? dx : 0), 5, 100-base.x);
      const h = clamp(base.h + (resize ? dy : 0), 5, 100-base.y);
      rect = {...base,preset:"custom",w,h,x:clamp(base.x+(resize?0:dx),0,100-w),y:clamp(base.y+(resize?0:dy),0,100-h)};
      paint();
    }
    box.onpointerdown = e => {
      const area = canvas.getBoundingClientRect(), base = rect;
      box.setPointerCapture(e.pointerId);
      box.onpointermove = ev => move(base, (ev.clientX-e.clientX)*100/area.width, (ev.clientY-e.clientY)*100/area.height,e.target===handle);
    };
    box.onlostpointercapture = () => box.onpointermove = null;
    box.onkeydown = e => {
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      move(rect, (e.key==="ArrowRight")-(e.key==="ArrowLeft"),(e.key==="ArrowDown")-(e.key==="ArrowUp"),e.shiftKey);
    };
    paint();
    body.append(h("h3",{},"Shot " + (row.index+1) + " · Video placement"), canvas,coords,
      group(button("Fit safe area",()=>{rect=fitRect(rect);paint();}),
        button("Reset",()=>{rect={...video.rect};paint();}),
        button("Apply position",async()=>{
          if (rect.preset !== "full" && (rect.y < 10 || rect.y+rect.h > 64.001)) return report("Fit the inset inside the safe area first.");
          if (rows()[row.index]?.shot_id !== row.shot_id) return report("Shot order changed. Reopen the editor.");
          if (await editShot({index:row.index,video:{rect}})) dialog.close();
          else report("Position not saved. Review the save failure.");
        },busy(),true)),hint("Drag the box or resize its lower right corner. Arrow keys move by 1%. Shift + arrows resize. Full-frame video is exempt from the guides."));
  }
  function stock(row) {
    if (!row) return body.append(hint("Plan a shot first."));
    const q = h("input",{type:"search",placeholder:"Search subject or mood","aria-label":"Search stock"});
    const select = (options,value) => h("select",{}, options.map(([id,text])=>h("option",{value:id,selected:id===value},text)));
    const style = project().video.preset === "Custom" ? "" : project().video.preset;
    const preset = row.video?.rect?.preset || "full";
    const match = h("input",{type:"checkbox",checked:!!style,disabled:!style});
    const slot = select([["","Any layout"], ...["full","split","pip","inset"].map(x=>[x,x])],preset);
    const light = select([["","Any brightness"],...["dark","medium_dark","medium","medium_light","light"].map(x=>[x,x])],"");
    const results = h("div",{class:"pt-grid"}), detail = h("div",{class:"pt-detail"});
    const prompt = h("textarea",{rows:3,value:row.video?.description || row.beat || ""});
    const token = epoch;
    let request = 0;
    async function search() {
      const seq = ++request;
      const params = new URLSearchParams({q:q.value,style:match.checked ? style : "",slot:slot.value,brightness:light.value});
      stopMedia();
      detail.replaceChildren(hint("Shot "+(row.index+1)+" · Choose a clip to preview. Use stock for atmospheric footage. Check contrast and avoid repeated shots."));
      results.textContent="Finding clips…";
      const {items} = await api("/video/stock?" + params);
      if (seq !== request || token !== epoch) return;
      results.replaceChildren();
      if (!items.length) results.append(hint("No ready clips. Try a broader search or another layout."));
      for (const item of items) {
        const url = "/soundstage/api/video/stock/clip?file=" + encodeURIComponent(item.filename);
        const used = rows().filter(r=>r.video?.media_file===item.filename);
        const adjacent = used.some(r=>Math.abs(r.index-row.index)===1);
        const choose = () => {
          stopMedia();
          const media = h("video",{src:url,controls:true,muted:true,loop:true,autoplay:true,playsInline:true});
          detail.replaceChildren(media,h("strong",{},item.title),
            hint("Avoid when · " + (item.avoid_when || "The scene needs a specific character or action.")),
            label("Generation prompt",prompt),
            button(adjacent ? "Already used next door" : "Attach to shot " + (row.index+1),async()=>{
              if (!prompt.value.trim()) return report("Enter a shot-specific generation prompt.");
              if (row.video_url && !confirm("Replace this shot’s current clip? The original file will be kept.")) return;
              await flush();
              await api(named("/project/video/stock"),{method:"POST", body:{shot_id:row.shot_id,previous:row.video?.media_file,preset:slot.value,description:prompt.value,filename:item.filename}});
              await loadProject(project().name,{keepPick:true});
              dialog.close();
              go(row.index);
            },adjacent || busy(),true));
        };
        const thumb = h("video",{src:url+"#t=0.1",muted:true,loop:true,preload:"metadata",playsInline:true});
        const tile = h("button",{type:"button",class:"pt-tile",onclick:choose,
          onpointerenter:()=>thumb.play().catch(()=>{}),onpointerleave:()=>thumb.pause()},
          thumb,h("strong",{},item.title || item.filename),h("small",{},item.recommended_duration_s+"s · "+item.brightness+
            (used.length ? " · Used on " + used.map(r=>r.index+1).join(", ") : "")));
        results.append(tile);
      }
    }
    q.onkeydown=e=>{if(e.key==="Enter") search().catch(err=>report(err.message));};
    for (const el of [slot,light,match]) el.onchange=()=>search().catch(err=>report(err.message));
    body.append(group(q,slot,light,label(style || "Match style",match),button("Search",search)),
      h("div",{class:"pt-stock"},results,detail));

    return search();
  }
  function assets() {
    if (!rows().length) return body.append(hint("Plan shots before selecting visual assets."));
    const list = h("div",{class:"pt-table"}), actions = h("div"), summary = h("p",{class:"small"});
    const locks = new Set(project().video.protected_shots);
    const changed = h("input",{type:"checkbox",checked:true,onchange:refresh});
    const isMissing = r=>r.video?.enabled && (r.video.state!=="ready" || !r.video_url || r.video_outdated);
    const isMissing3d = r=>r.model3d?.enabled && (r.model3d.state!=="ready" || !r.model3d_url);
    const protect = async locked=>{
      const response = await videoCall("/project/video/protect",{ids:[...selected],locked});
      if (response) open("Assets");
      else report("Could not update protection. Check active jobs and try again.");
    };
    function refresh() {
      const plan = impact(project(),selected,changed.checked);
      summary.textContent = selected.size+" selected · "+plan.locked+" protected · "+plan.images.length+" stills · "+plan.videos.length+" videos"+
        (plan.models3d.length ? " · "+plan.models3d.length+" 3D objects" : "")+". "+
        (plan.dependents.length ? "Recheck masks, depth and effects for shots "+plan.dependents.map(r=>r.index+1).join(", ")+" after drawing." : "Other shots stay unchanged.");
      const run = async kind=>{
        const targets=plan[kind].map(r=>r.index);
        const label = kind === "models3d" ? "3D objects" : kind;
        if (!confirm("Generate "+label+" for shots "+targets.map(i=>i+1).join(", ")+"? Existing outputs for these slots may be replaced.")) return;
        dialog.close();
        if (kind==="images") await drawImages(targets, plan.images.map(r=>r.shot_id));
        else if (kind==="models3d") await videoCall("/project/video/slot-model3d/generate",{only:targets,shot_ids:plan.models3d.map(r=>r.shot_id),source_kind:"text"});
        else await videoCall("/project/video/slot-video/generate",{only:targets,shot_ids:plan.videos.map(r=>r.shot_id),enhance_prompt:project().video.enhance_video_prompt!==false,...writerService()});
      };
      const canDraw = state.boot.gpu || state.boot.video?.engines?.some(e=>e.id===project().video.engine && e.api) || project().video.engine==="gpt_image";
      actions.replaceChildren(group(button("Protect",()=>protect(true),busy() || !selected.size),
        button("Unlock",()=>protect(false),busy() || !selected.size),
        button("Draw selected",()=>run("images"),busy() || !plan.images.length || !canDraw,true),
        button("Generate videos",()=>run("videos"),busy() || !plan.videos.length || !state.boot.gpu,true),
        plan.models3d.length ? button("Generate 3D",()=>run("models3d"),busy() || !state.boot.gpu,true) : null));
    }
    const choose = predicate=>{
      selected = new Set(rows().filter(predicate).map(r=>r.shot_id));
      for(const input of list.querySelectorAll("input")) input.checked = selected.has(input.value);
      refresh();
    };
    for (const row of rows()) {
      const id = row.shot_id;
      const check = h("input",{type:"checkbox","aria-label":"Select shot "+(row.index+1),value:id,checked:selected.has(id),
        onchange:e=>{if(e.target.checked)selected.add(id);else selected.delete(id);refresh();}});
      list.append(group(check,button("Shot "+(row.index+1),()=>go(row.index)),
        row.image?h("img",{src:row.image,loading:"lazy",alt:""}):null,
        h("span",{class:"pt-beat"},row.beat || row.prompt || id),
        h("small",{},[locks.has(id)?"Protected":"",row.mode==="motion"?"HyperFrame":row.status,row.video_outdated?"Video outdated":isMissing(row)?"Video missing":row.video?.enabled?"Video ready":"",isMissing3d(row)?"3D missing":row.model3d?.enabled?"3D ready":""].filter(Boolean).join(" · ")),
        button("Stock",()=>open("Stock",row.index)),row.video?.enabled?button("Position",()=>open("Position",row.index)):null));
    }
    body.append(group(button("All",()=>choose(()=>true)),button("None",()=>choose(()=>false)),
      button("Needs work",()=>choose(r=>r.status!=="drawn" || isMissing(r) || isMissing3d(r))),
      button("In range",()=>choose(r=>r.start<range().end && r.end>range().start),!project().result),
      label("Only missing or changed",changed)),summary,actions,list,
      hint("Protection skips still and video regeneration, including batch redraws. It does not block manual edits or replanning. Video generation requires GPU Studio."));
    refresh();
  }
  async function continuity() {
    const token=epoch;
    const {continuity:data}=await api(named("/project/continuity"));
    if(token!==epoch)return;
    body.append(h("h3",{},"Character references and lighting"));
    for (const voice of project().cast || []) {
      const key=voice.name.toLowerCase().replaceAll(" ","_");
      const appearances=rows().filter(r=>r.subjects?.includes(key) || r.prompt?.toLowerCase().includes("@"+key));
      body.append(group(button(voice.name,()=>{dialog.close();navigate({screen:"cast",kind:"voice",slot:voice.slot});}),
        h("small",{},voice.avatar?.avatar_id || "No avatar"), h("small",{},appearances.length+" linked shots")),
        group(...appearances.map(r=>h("button",{type:"button",class:"pt-tile",onclick:()=>go(r.index)},
          r.image?h("img",{loading:"lazy",src:r.image,alt:""}):null,"Shot "+(r.index+1)))));
    }
    for(const issue of data.voice_conflicts)body.append(hint(issue.character+" · "+issue.issues.join(", ")));
    for(const item of data.lighting_shifts)body.append(group(button("Shot "+(item.shot_index+1),()=>go(item.shot_index)),item.suggestion));
    if(!data.voice_conflicts.length && !data.lighting_shifts.length)body.append(hint("No voice or lighting conflicts flagged. Review the linked stills visually."));
  }
  async function checkpoints() {
    const token=epoch;
    const path=named("/project/checkpoints");
    const {items}=await api(path);
    if(token!==epoch)return;
    const name=h("input",{placeholder:"Checkpoint name",maxLength:60});
    const create=async()=>{
      if(!name.value.trim())return report("Enter a checkpoint name.");
      await flush();
      report("Saving a local project archive…");
      await api(path,{method:"POST",body:{label:name.value}});
      await open("Checkpoints");
    };
    body.append(group(name,button("Save checkpoint",create,busy(),true)),
      hint("Stores a local project archive including media. This can take time and disk space. Restore creates a separate project. Checkpoints are listed by original project name."));
    for(const item of items)body.append(group(h("strong",{},item.label),h("span",{},new Date(item.created*1000).toLocaleString()),h("small",{},(item.bytes/1048576).toFixed(1)+" MB"),
      button("Restore as copy",async()=>{
        await flush();
        report("Restoring a separate copy…");
        const restored=await api(path,{method:"POST",body:{restore:item.id}});
        state.boot.projects=restored.projects;
        dialog.close();
        await loadProject(restored.name);
      },busy())));
  }
  async function open(next="Assets", index=state.shotPick) {
    if (!project()) return;
    const token=++epoch;
    if (playback.requested()) playback.pause();
    if(selectionOwner!==project().name) {selected.clear();selectionOwner=project().name;}
    const ids = new Set(rows().map(r=>r.shot_id));
    selected = new Set([...selected].filter(id=>ids.has(id)));
    if(!selected.size && rows()[index])selected.add(rows()[index].shot_id);
    tab=next;
    stopMedia();
    body.replaceChildren();
    note.textContent="";
    if(!dialog.open)dialog.showModal();
    $("pt-tabs").replaceChildren(...["Range","Assets","Position","Stock","Continuity","Checkpoints"].map(key=>
      button(key,()=>open(key,index),false,key===tab)));
    try {
      await flush();
      if(token!==epoch)return;
      await ({Range:rangeEditor,Assets:assets,Position:placement,Stock:stock,Continuity:continuity,Checkpoints:checkpoints})[next](rows()[index]);
    } catch(error){if(token===epoch)report(error.message);}
  }
  dialog.onclose=()=>{epoch++;stopMedia();};
  $("pt-open").onclick=()=>open();
  document.addEventListener("keydown",e=>{
    if(!project()?.result || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || e.isComposing ||
       document.querySelector("dialog[open]") || e.target.closest("textarea,input,select,[contenteditable]"))return;
    if(["i","o"].includes(e.key.toLowerCase())) mark(e.key.toLowerCase());
    if(e.shiftKey && ["ArrowLeft","ArrowRight"].includes(e.key)){
      e.preventDefault();
      playback.pause();
      seek(clamp(player().currentTime+(e.key==="ArrowLeft"?-1:1)/24,0,project().result.duration));
    }
  });
  return {open, reset, snap, switchRange, monitor, paintRange};
}

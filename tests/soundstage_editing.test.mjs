import test from "node:test";
import assert from "node:assert/strict";
import {atTime, createRecovery, matchingEntries, projectEntries} from "../h3_ui/soundstage/page/editing.js";
import {computeGenerationOverview as inspect} from "../h3_ui/soundstage/page/generation_center.js";
import {createProjects} from "../h3_ui/soundstage/page/project.js";

test("saved production readiness separates video input, missing render and stale mix", () => {
  const row = {status: "drawn", video: {enabled: true, state: "ready"}};
  const project = {lines: 1, speakers: [{ready: true}], result: {duration: 6},
    video: {plan: {rows: [row]}, stills: {shots: [{}]}}};
  const check = () => inspect(project, {video: {}});
  assert.equal(check().canRender, false);
  assert.equal(check().issues[0].shot, 0);
  assert.equal(check().stagesDone, 3);
  row.video_url = "/clip";
  assert.equal(check().canRender, true);
  assert.equal(check().stagesDone, 4);
  project.video.latest = {current: true};
  assert.equal(check().stagesDone, 5);
  project.result.script_outdated = true;
  assert.equal(check().canRender, false);
  assert.equal(check().issues[0].severity, "outdated");
  delete project.result.script_outdated;
  project.video.plan.stale = true;
  assert.equal(check().canRender, false);
  assert.equal(check().issues[0].screen, "illustrate");
  assert.equal(inspect({video: {}}, {video: {}}).canRender, false);
});

test("show simultaneous jobs and keep failed job review separate", () => {
  const info = inspect({}, {}, {castRun: {active:true}, videoRun: {active:true}, run:{error:"Offline"}});
  assert.deepEqual(info.jobs.map(job => job.kind), ["cast", "video"]);
  assert.equal(info.issues.at(-1).severity, "review");
});

test("exact numeric navigation beats incidental matches and preserves overlapping speakers", () => {
  const entries = projectEntries({video:{plan:{rows:Array.from({length:12}, () => ({beat:"12 seconds"}))}},
    script:{text:"转场\nElena: Hello"}});
  assert.deepEqual(matchingEntries(entries, "shot 12").map(item => item.shot), [11]);
  assert.equal(matchingEntries(entries, "转场")[0].source, 1);
  const lines = [{start:0,end:1},{start:1.1,end:3},{start:2,end:4}];
  assert.equal(atTime(lines,1,0),1);
  assert.equal(atTime(lines,2.5,2),2);
  assert.equal(atTime([],1,0),-1);
});

test("recovery isolates projects and retains the previous draft through unrelated saves", () => {
  const map = new Map();
  const storage = {getItem:k=>map.get(k),setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k)};
  const first = createRecovery(storage);
  first.open("one");
  first.capture("one",{script:{text:"unsent"}, settings:{}});
  const reload = createRecovery(storage);
  assert.deepEqual(reload.open("two"),[]);
  assert.deepEqual(reload.open("one"),[{script:{text:"unsent"}}]);
  reload.capture("one",{script:{}});
  assert.equal(reload.open("one").length,1);
  reload.discard("one");
  assert.deepEqual(createRecovery(storage).open("one"),[]);
});

test("plan retry preserves nested edits in order and rejects a different shot ID", async () => {
  const video = {plan:{rows:[{shot_id:"a"}]}};
  const state = {project:{name:"x",video}};
  const noop = () => {};
  const sent = [];
  const {saves} = createProjects({state,named:p=>p,renderSaveState:noop,toast:noop,renderVideo:noop,
    renderSteps:noop,renderActions:noop,renderPlayer:noop,sync:noop,
    api:async(path,{body})=>{
      sent.push([path,body]);
      if(sent.length===1) throw new Error("Disconnected");
      return {video};
    }});
  const enqueue = (id,video) => saves.queue("x","plan:shot:"+id,{shotId:"a",body:{index:0,video}});
  enqueue(1,{enabled:true});
  enqueue(2,{description:"rain"});
  await assert.rejects(saves.flush("x"),/Disconnected/);
  assert.equal(saves.unsaved(),true);
  await saves.flush("x");
  assert.equal(saves.unsaved(),false);
  assert.deepEqual(sent.slice(1).map(([,b])=>b.video),[{enabled:true},{description:"rain"}]);
  enqueue(3,{enabled:false});
  video.plan.rows[0].shot_id="b";
  await assert.rejects(saves.flush("x"),/Shot order/);
  assert.equal(sent.length,3);
  const failure = saves.failure("x");
  assert.equal(saves.discardFailed("x", new Error("other")), false);
  assert.equal(saves.discardFailed("x", failure.error), true);
  assert.equal(saves.unsaved(), false);
});

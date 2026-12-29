import test from "node:test";
import assert from "node:assert/strict";
import {fitRect, impact, snapTime, takeCompare} from "../h3_ui/soundstage/page/production.js";
import {computeGenerationOverview} from "../h3_ui/soundstage/page/generation_center.js";

test("fit safe band preserves visual settings and bounds the entire inset", () => {
  const rect = fitRect({x:90,y:80,w:50,h:64,radius:4,fit:"cover"});
  assert.deepEqual(rect,{x:50,y:10,w:50,h:54,radius:4,fit:"cover",preset:"custom"});
  assert.deepEqual(fitRect(rect),rect);
});

test("snap only within the pointer tolerance, resolving the nearest cut", () => {
  const cues = [{start:1,end:3},{start:3.04,end:4}];
  assert.equal(snapTime(3.03,cues,.06),3.04);
  assert.equal(snapTime(2,cues,.06),2);
});

test("selected generation skips locked shots, motion stills and unchanged inputs", () => {
  const rows = [
    {shot_id:"a",index:0,status:"changed",image:"old"},
    {shot_id:"b",index:1,status:"todo"},
    {shot_id:"c",index:2,status:"drawn",mode:"motion",video:{enabled:true,state:"planned"}},
    {shot_id:"d",index:3,status:"drawn",video:{enabled:true,state:"ready"},video_url:"ready",video_outdated:true},
    {shot_id:"e",index:4,status:"drawn"},
  ];
  const project = {video:{plan:{rows},protected_shots:["b"]}};
  const selection = new Set(rows.map(r=>r.shot_id));
  const plan = impact(project,selection,true);
  assert.equal(plan.locked,1);
  assert.deepEqual(plan.images,[rows[0]]);
  assert.deepEqual(plan.videos,[rows[2],rows[3]]);
  assert.deepEqual(plan.dependents,[rows[0]]);
  assert.deepEqual(impact(project,selection,false).images,[rows[0],rows[3],rows[4]]);
  assert.ok(computeGenerationOverview(project,{video:{}}).issues.some(i=>i.shot===3 && i.severity==="outdated"));
});

test("switching audition sides preserves time without activating another take", async () => {
  const h = (tag, props, ...children) => ({tag, ...props, children});
  const takes = [{id:"first", active:true}, {id:"second"}];
  const {children:[,a,b,audio]} = takeCompare(h, takes, id => "/audio/" + id, () => {});
  audio.play = async () => { audio.paused = false; };
  a.children[0].value = "first";
  b.children[0].value = "second";
  await a.children[1].onclick();
  assert.equal(audio.src, "/audio/first");
  audio.currentTime = 2.25;
  await b.children[1].onclick();
  assert.equal(audio.src, "/audio/second");
  assert.equal(audio.currentTime, 2.25);
  assert.equal(takes[0].active, true);
  audio.paused = true;
  await a.children[1].onclick();
  assert.equal(audio.currentTime, 0);
});

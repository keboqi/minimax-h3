import test from "node:test";
import assert from "node:assert/strict";
import {
  buildExportPreflight,
  filterReviewIssues,
  formatReviewTime,
  stepIssueIndex,
} from "../h3_ui/soundstage/page/review.js";

test("formatReviewTime formats seconds cleanly and handles invalid values", () => {
  assert.equal(formatReviewTime(0), "00:00");
  assert.equal(formatReviewTime(134.8), "02:14");
  assert.equal(formatReviewTime(364.72), "06:04");
  assert.equal(formatReviewTime(-1), "—");
  assert.equal(formatReviewTime(null), "—");
});

test("filterReviewIssues separates blockers, warnings, effects and ignored items", () => {
  const report = {
    issues: [
      {id: "a", category: "composition", severity: "error", ignored: false},
      {id: "b", category: "effects", severity: "warning", ignored: false},
      {id: "c", category: "script", severity: "warning", ignored: true},
      {id: "d", category: "audio", severity: "warning", ignored: false},
    ],
  };
  assert.deepEqual(filterReviewIssues(report, {tab: "all"}).map((i) => i.id), ["a", "b", "d"]);
  assert.deepEqual(filterReviewIssues(report, {tab: "all", showIgnored: true}).map((i) => i.id), ["a", "b", "c", "d"]);
  assert.deepEqual(filterReviewIssues(report, {tab: "blockers"}).map((i) => i.id), ["a"]);
  assert.deepEqual(filterReviewIssues(report, {tab: "warnings"}).map((i) => i.id), ["b", "d"]);
  assert.deepEqual(filterReviewIssues(report, {tab: "effects"}).map((i) => i.id), ["a", "b"]);
});

test("stepIssueIndex wraps cleanly in both directions", () => {
  assert.equal(stepIssueIndex(0, 0, 1), -1);
  assert.equal(stepIssueIndex(3, 0, -1), 2);
  assert.equal(stepIssueIndex(3, 2, 1), 0);
  assert.equal(stepIssueIndex(3, -1, 1), 0);
  assert.equal(stepIssueIndex(3, -1, -1), 2);
});

test("buildExportPreflight merges server blockers, client readiness and open review notes", () => {
  const clean = buildExportPreflight(
    {export_preflight: {can_export: true, blockers: [], warnings: [], open_notes: [], export_current: true}},
    {mixReady: true, issues: [], exportInfo: {current: true}},
  );
  assert.equal(clean.canExport, true);
  assert.equal(clean.needsConfirmation, false);

  const warned = buildExportPreflight(
    {
      export_preflight: {
        can_export: true,
        blockers: [],
        warnings: [{id: "w1", label: "Long shot"}],
        open_notes: [{id: "n1", time: 12, text: "Check audio pop"}],
      },
    },
    {mixReady: true, issues: [{screen: "illustrate", severity: "outdated", label: "Shot 2 · Outdated visual"}]},
  );
  assert.equal(warned.canExport, true);
  assert.equal(warned.needsConfirmation, true);
  assert.equal(warned.warnings.length, 2);
  assert.equal(warned.openNotes.length, 1);

  const blocked = buildExportPreflight(
    {export_preflight: {can_export: false, blockers: [{id: "e1", category: "composition", label: "Outside safe band"}]}},
    {mixReady: false, speech: {ready: true}, issues: []},
  );
  assert.equal(blocked.canExport, false);
  assert.equal(blocked.needsConfirmation, true);
  assert.equal(blocked.blockers.length, 2);
});

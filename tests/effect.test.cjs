// Contract tests for the Audacity-facing edit. The numerical tests use the real native ABI.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function fixture() {
    const state = { commits: 0, aborts: 0, closed: 0, releases: 0, tracks: [], reads: [] };
    const task = { cancelled: false, report: () => !task.cancelled };
    const session = {};
    const input = { channels: [{}], sampleCount: 32, channelCount: 1, release() { state.releases++; } };
    const track = {
        name: "Mix", channelCount: 1,
        openReader(options) {
            assert.equal(options.start, 2);
            assert.equal(options.sampleRate, 44100);
            let sent = false;
            return { read() {
                if (sent) return null;
                sent = true;
                return input;
            } };
        }
    };
    const selection = { start: 2, end: 2 + 32 / 44100, duration: 32 / 44100, audioTracks: [track] };
    const edit = {
        selection,
        createAudioWriter(format) {
            assert.equal(format.channelCount, 2);
            return {
                createChunk(n) {
                    assert.equal(n, 32);
                    return { channels: [{}, {}], release() { state.releases++; } };
                },
                write() { return !state.failWrite; },
                addTrack(name, start) { state.tracks.push([name, start]); return true; }
            };
        },
        commit() { state.commits++; },
        abort() { state.aborts++; }
    };
    const handle = {};
    const library = {
        dispatch(op, args) {
            assert.equal(args[0], handle);
            switch (op) {
            case "capacity": return 44100;
            case "append": assert.equal(args[1], input.channels[0]); return;
            case "read": state.reads.push(args[1]); return;
            case "close": state.closed++; return;
            case "cancel": state.cancelled = true; return;
            default: assert.fail(op);
            }
        },
        async dispatchWorker(op, args) {
            if (op === "load") {
                assert.equal(args[1], (1 << 2) | (1 << 7));
                return handle;
            }
            assert.equal(op, "advance");
            assert.equal(args[1], true);
            if (state.cancel) {
                task.cancelled = true;
                effect.poll(task);
            }
            return 32;
        }
    };
    const modules = {
        "Audacity.Project": { beginEdit(name, arg) { assert.equal(arg, session); return edit; } },
        "MuseApi.Native": { open(name) { assert.equal(name, "deformer"); return library; } }
    };
    const entry = require("../manifest.json").contributes["audacity.effects"][0];
    const context = { exports: {}, require: id => modules[id] };
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, "..", entry.script), "utf8"), context);
    const effect = context.exports.createEffect();
    const settings = { checkpoint: "model.pt", vocals: true, pitched_perc: true, device: "cpu" };
    return { state, effect, selection, run: () => effect.process(settings, session, task) };
}

test("selected stems use the correct slots and share one project edit", async () => {
    const { run, state } = fixture();
    await run();
    assert.deepEqual(state.reads, [0, 1]);
    assert.deepEqual(state.tracks, [["Mix – Vocals", 2], ["Mix – Pitched percussion", 2]]);
    assert.equal(state.commits, 1);
    assert.equal(state.aborts, 0);
    assert.equal(state.closed, 1);
    assert.equal(state.releases, 2);
});

test("invalid settings or a multi-track selection do not start separation", () => {
    const { run, effect, selection, state } = fixture();
    assert.equal(effect.parameters().filter(p => p.type === "bool").length, 12);
    assert.match(effect.validate({ checkpoint: "" }), /checkpoint/);
    assert.match(effect.validate({ checkpoint: "model.pt" }), /stem/);
    selection.audioTracks.push(selection.audioTracks[0]);
    assert.throws(run, /one mono or stereo/);
    assert.equal(state.aborts, 1);
    assert.equal(state.commits, 0);
});

for (const failure of ["cancel", "failWrite"]) {
    test(failure + " closes the model and discards the edit", async () => {
        const { run, state } = fixture();
        state[failure] = true;
        await assert.rejects(run(), failure === "cancel" ? /cancelled/ : /write/);
        if (failure === "cancel") assert.equal(state.cancelled, true);
        assert.equal(state.closed, 1);
        assert.equal(state.aborts, 1);
        assert.equal(state.commits, 0);
        assert.deepEqual(state.tracks, []);
    });
}

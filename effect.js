const project = require("Audacity.Project");
const nativeApi = require("MuseApi.Native");
const rate = 44100;

// The index is also the bit in the native decoder mask.
const stems = [
    ["drums", "Drums"], ["bass", "Bass"], ["vocals", "Vocals"], ["piano", "Piano"],
    ["ac_guitar", "Acoustic guitar"], ["e_guitar", "Electric guitar"], ["wind", "Wind"],
    ["pitched_perc", "Pitched percussion"], ["keys", "Keys"], ["sitar", "Sitar"],
    ["sfx", "Sound effects"], ["strings", "Strings"]
];

function parameters() {
    return [
        { id: "checkpoint", name: "DeFormer checkpoint", type: "file", defaultValue: "",
          description: "Select a trusted DeFormer v1 .pt file from facebook/DeFormer." },
        { id: "device", name: "Processor", type: "enum", defaultValue: "auto",
          description: "On Apple Silicon, Automatic uses MLX (FP16). GPU uses LibTorch (FP32).",
          choices: [{ token: "auto", name: "Automatic" }, { token: "gpu", name: "GPU" },
                    { token: "cpu", name: "CPU" }] }
    ].concat(stems.map(function(stem) {
        return { id: stem[0], name: stem[1], type: "bool", defaultValue: true };
    }));
}

function validate(settings) {
    if (!settings.checkpoint.trim()) {
        return "Choose a DeFormer checkpoint (.pt).";
    }
    if (!stems.some(function(stem) { return settings[stem[0]]; })) {
        return "Choose at least one stem.";
    }
    return "";
}

exports.createEffect = function() {
    let library;
    let job;
    let completed;
    let windows;
    let running;

    function poll(task) {
        if (!job) {
            return;
        }
        if (running && !task.cancelled) {
            const fraction = library.dispatch("progress", [job]);
            task.report(Math.min(0.99, (completed + fraction) / windows), "Separating stems");
        }
        if (task.cancelled) {
            library.dispatch("cancel", [job]);
        }
    }

    function process(settings, session, task) {
        library = nativeApi.open("deformer");
        if (!library) {
            throw new Error("Could not load the native DeFormer library. Check the platform and LibTorch installation.");
        }
        const edit = project.beginEdit("DeFormer Stem Separation", session);
        const selection = edit.selection;
        if (selection.audioTracks.length !== 1 || selection.duration <= 0) {
            edit.abort();
            throw new Error("Select a time range on one mono or stereo track.");
        }

        const track = selection.audioTracks[0];
        const reader = track.openReader({ start: selection.start, end: selection.end,
                                          channelCount: track.channelCount, sampleRate: rate });
        const targets = [];
        let mask = 0;
        stems.forEach(function(stem, index) {
            if (settings[stem[0]]) {
                mask |= 1 << index;
                targets.push({ name: track.name + " – " + stem[1],
                               writer: edit.createAudioWriter({ sampleRate: rate, channelCount: 2 }) });
            }
        });

        // Audacity retains writer chunks for the edit lifetime. Reuse each
        // size across windows and stems so memory stays bounded on long songs.
        const buffers = {};
        completed = 0;
        function write(count) {
            for (let offset = 0; offset < count; offset += 65536) {
                const size = Math.min(65536, count - offset);
                if (!buffers[size]) {
                    buffers[size] = targets[0].writer.createChunk(size);
                }
                const buffer = buffers[size];
                targets.forEach(function(target, index) {
                    library.dispatch("read", [job, index, offset, buffer.channels[0], buffer.channels[1]]);
                    if (!target.writer.write(buffer)) {
                        throw new Error("Could not write " + target.name);
                    }
                });
            }
        }

        function step() {
            if (task.cancelled || !task.report(Math.min(0.99, completed / windows), "Separating stems")) {
                throw new Error("Separation cancelled.");
            }
            let needed = library.dispatch("capacity", [job]);
            while (needed > 0) {
                const input = reader.read(Math.min(65536, needed));
                if (!input) {
                    break;
                }
                try {
                    const args = [job, input.channels[0]];
                    if (input.channelCount === 2) {
                        args.push(input.channels[1]);
                    }
                    library.dispatch("append", args);
                    needed -= input.sampleCount;
                } finally {
                    input.release();
                }
            }

            const last = needed > 0;
            running = true;
            return library.dispatchWorker("advance", [job, last]).then(function(count) {
                running = false;
                ++completed;
                if (task.cancelled) {
                    throw new Error("Separation cancelled.");
                }
                write(count);
                if (!last) {
                    return step();
                }
                if (!task.report(1, "Adding stem tracks")) {
                    throw new Error("Separation cancelled.");
                }
                targets.forEach(function(target) {
                    if (!target.writer.addTrack(target.name, selection.start)) {
                        throw new Error("Could not add " + target.name);
                    }
                });
                edit.commit();
                return true;
            });
        }

        function close() {
            Object.keys(buffers).forEach(function(key) { buffers[key].release(); });
            running = false;
            if (job) {
                library.dispatch("close", [job]);
                job = null;
            }
        }

        if (!task.report(0, "Loading DeFormer")) {
            edit.abort();
            return false;
        }
        return library.dispatchWorker("load", [settings.checkpoint, mask, settings.device])
            .then(function(handle) {
                job = handle;
                const length = library.dispatch("capacity", [job]);
                const samples = Math.round(selection.duration * rate);
                windows = 1 + Math.ceil(Math.max(0, samples - length) / (length / 2));
                return step();
            }).then(function() {
                close();
                return true;
            }, function(error) {
                close();
                edit.abort();
                throw error;
            });
    }

    return { parameters: parameters, validate: validate, process: process, poll: poll };
};

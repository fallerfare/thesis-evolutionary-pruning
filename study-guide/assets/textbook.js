(() => {
    "use strict";
    const root = document.documentElement;
    const theme = document.querySelector("#theme");
    const read = (key) => {
        try { return localStorage.getItem(key); } catch { return null; }
    };
    const save = (key, value) => {
        try { localStorage.setItem(key, value); return true; } catch { return false; }
    };

    function applyTheme(setting) {
        root.dataset.theme = setting;
        theme.textContent = setting === "dark" ? "Light mode" : "Dark mode";
    }
    applyTheme(read("evohybrid.theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
    theme.addEventListener("click", () => {
        const setting = root.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(setting);
        save("evohybrid.theme", setting);
    });

    const search = document.querySelector("#search");
    const results = document.querySelector("#search-results");
    search.addEventListener("input", () => {
        const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
        results.replaceChildren();
        results.hidden = terms.length === 0;
        if (!terms.length) return;
        const matches = (window.EVOHYBRID_SEARCH || []).filter((entry) =>
            terms.every((term) => entry.text.includes(term))).slice(0, 12);
        for (const entry of matches) {
            const li = document.createElement("li");
            const link = document.createElement("a");
            link.href = entry.url;
            link.textContent = entry.title;
            li.append(link);
            results.append(li);
        }
        if (!matches.length) {
            const li = document.createElement("li");
            li.textContent = "No sections match these terms.";
            results.append(li);
        }
    });
    search.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
            search.value = "";
            search.dispatchEvent(new Event("input"));
        }
        if (event.key === "ArrowDown") results.querySelector("a")?.focus();
    });

    for (const button of document.querySelectorAll("[data-copy]")) {
        button.addEventListener("click", async () => {
            const code = button.closest(".code").querySelector("code");
            try {
                if (!navigator.clipboard) throw new Error("Clipboard API unavailable");
                await navigator.clipboard.writeText(code.textContent);
                button.textContent = "Copied";
            } catch {
                const selection = window.getSelection();
                const range = document.createRange();
                range.selectNodeContents(code);
                selection.removeAllRanges();
                selection.addRange(range);
                button.textContent = document.execCommand("copy") ? "Copied" : "Code selected";
            }
            window.setTimeout(() => { button.textContent = "Copy code"; }, 1800);
        });
    }

    const checks = [...document.querySelectorAll("[data-requirement]")];
    if (checks.length) {
        const progress = document.querySelector("#course-progress");
        const status = document.querySelector("#progress-status");
        function report() {
            const completed = checks.filter((check) => check.checked).length;
            progress.max = checks.length;
            progress.value = completed;
            status.textContent = completed + " of " + checks.length + " requirements checked";
        }
        for (const check of checks) {
            const key = "evohybrid.requirement." + check.dataset.requirement;
            check.checked = read(key) === "true";
            check.addEventListener("change", () => {
                if (!save(key, String(check.checked))) {
                    document.querySelector("#progress-storage").textContent = "Progress is available for this session.";
                }
                report();
            });
        }
        report();
    }

    const lab = document.querySelector("[data-lab]");
    if (!lab) return;
    const inputs = [...lab.querySelectorAll("input, select")];
    const output = lab.querySelector("output");
    const fill = lab.querySelector(".fill");
    const integer = new Intl.NumberFormat("en-US");
    const format = (value, places) => Number(value).toFixed(places);
    const renderers = {
        shapes([tokens, kvHeads]) {
            const groups = 4 / kvHeads;
            return ["Q: [1, 4, " + tokens + ", 4] · K/V: [1, " + kvHeads + ", " + tokens + ", 4] · "
                    + groups + " query heads per KV head. Scores: [1, 4, " + tokens + ", " + tokens + "].",
                    100 * tokens / 12];
        },
        operators([rank, correlation]) {
            const tail = [9, 4, 1, .25].slice(rank).reduce((sum, value) => sum + value, 0);
            const rho = correlation / 100;
            const joint = (5 - 4 * rho) / (1 - rho * rho);
            return ["SVD discarded energy " + format(tail, 2) + " · OBS joint saliency "
                    + format(joint, 2) + " · scalar sum 5.00 (correlation " + format(rho, 2) + ").",
                    100 * rank / 4];
        },
        budget([headsRemoved, mlpGroups, target]) {
            const dense = 493961216;
            const blocks = 357826560;
            const saved = 24 * (2 * 896 * 64 * headsRemoved + 3 * 896 * 32 * mlpGroups);
            const actual = dense - saved;
            const cap = Math.floor((100 - target) * dense / 100);
            return [integer.format(actual) + " MACs/token · " + format(100 * saved / dense, 2)
                    + "% whole, " + format(100 * saved / blocks, 2) + "% blocks · "
                    + (actual <= cap ? "within " : "above ") + integer.format(cap) + " MAC ceiling.",
                    100 * saved / dense];
        },
        evaluation([probability]) {
            const p = .75;
            const q = probability / 100;
            const kl = p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));
            return ["Student P(token A) = " + format(q, 2) + " · teacher-to-student KL "
                    + format(kl, 4) + " nats · single-target perplexity " + format(1 / q, 3) + " for token A.",
                    probability];
        },
        memory([tokens, chunk]) {
            const vocab = 151936;
            const full = tokens * vocab * 2 / 1048576;
            const part = tokens * chunk * 2 / 1048576;
            return ["One full logits tensor: " + format(full, 2) + " MiB · one chunk: " + format(part, 2)
                    + " MiB · " + Math.ceil(vocab / chunk) + " chunks per pass.", 100 * part / full];
        },
        matching([tolerance]) {
            const gaps = [12, 18, 31];
            const matches = gaps.filter((gap) => gap <= tolerance).length;
            return [matches + " of 3 seed pairs match at " + tolerance + " MACs/token tolerance. Gaps: "
                    + gaps.join(", ") + " MACs/token.", 100 * matches / gaps.length];
        },
    };
    function update() {
        const [label, percentage] = renderers[lab.dataset.lab](inputs.map((input) => Number(input.value)));
        output.textContent = label;
        fill.style.width = percentage + "%";
    }
    for (const input of inputs) input.addEventListener("input", update);
    update();
})();
(() => {
    "use strict";
    const lab = document.querySelector("[data-search-simulator]");
    if (!lab) return;

    const names = ["Attention A", "Attention B", "MLP"];
    const kinds = ["attention", "attention", "mlp"];
    const operators = ["dense", "OBS", "SVD", "OBS", "SVD"];
    const rungs = [0, 1, 1, 2, 2];
    const costs = [100, 80, 78, 60, 58];
    const losses = [
        [0, .21, .11, .27, .29],
        [0, .54, .63, 1.02, .92],
        [0, .42, .33, .75, .70],
    ];
    const output = lab.querySelector("output");
    const allocation = lab.querySelector("[data-allocation]");
    const history = lab.querySelector("[data-history]");
    const historyText = lab.querySelector("[data-trace-text]");
    const total = (genes) => 40 + genes.reduce((sum, gene) => sum + costs[gene], 0);
    const error = (genes) => genes.reduce((sum, gene, block) => sum + losses[block][gene], 0);

    function repair(genes, cap) {
        const repaired = genes.slice();
        while (total(repaired) > cap) {
            let choice = null;
            for (const [block, old] of repaired.entries()) {
                for (const [candidate, cost] of costs.entries()) {
                    const saved = costs[old] - cost;
                    if (saved <= 0) continue;
                    const penalty = (losses[block][candidate] - losses[block][old]) / saved;
                    if (!choice || penalty < choice.penalty) choice = { block, candidate, penalty };
                }
            }
            if (!choice) return null;
            repaired[choice.block] = choice.candidate;
        }
        return repaired;
    }

    function neighbors(parent) {
        const switches = [];
        const swaps = [];
        for (const [i, a] of parent.entries()) {
            for (const [candidate, rung] of rungs.entries()) {
                if (rung === rungs[a] && operators[candidate] !== operators[a]) {
                    const child = parent.slice();
                    child[i] = candidate;
                    switches.push(child);
                }
            }
            for (const [j, b] of parent.entries()) {
                if (i === j || kinds[i] !== kinds[j]) continue;
                for (const [up, upRung] of rungs.entries()) {
                    if (upRung !== rungs[a] + 1 || (rungs[a] && operators[a] !== operators[up])) continue;
                    for (const [down, downRung] of rungs.entries()) {
                        if (downRung !== rungs[b] - 1 || (downRung && operators[b] !== operators[down])) continue;
                        const child = parent.slice();
                        child[i] = up;
                        child[j] = down;
                        swaps.push(child);
                    }
                }
            }
        }
        return [switches, swaps];
    }

    function run() {
        const controls = lab.querySelectorAll("input");
        const [cap, offspring, generations, switchPercent] =
            [...controls].slice(0, 4).map((input) => Number(input.value));
        const allowRepair = controls[4].checked;
        let state = 571;
        function random() {
            state = (Math.imul(1664525, state) + 1013904223) >>> 0;
            return state / 4294967296;
        }

        let parent = [0, 1, 2, 3, 4].map((choice) => [choice, choice, choice])
            .find((uniform) => total(uniform) <= cap);
        let rejected = 0;
        let repairedCount = 0;
        const visited = new Set([parent.join(",")]);
        const trace = [error(parent)];

        for (let generation = 0; generation < generations; generation++) {
            const [switches, swaps] = neighbors(parent);
            let winner = parent;
            for (let proposal = 0; proposal < offspring; proposal++) {
                const pool = random() * 100 < switchPercent ? switches : swaps;
                if (!pool.length) continue;
                let child = pool[Math.floor(random() * pool.length)];
                if (total(child) > cap) {
                    if (!allowRepair) {
                        rejected++;
                        continue;
                    }
                    child = repair(child, cap);
                    if (!child) {
                        rejected++;
                        continue;
                    }
                    repairedCount++;
                }
                visited.add(child.join(","));
                if (error(child) < error(winner)) winner = child;
            }
            parent = winner;
            trace.push(error(parent));
        }

        output.textContent = cap + " MAC ceiling · " + total(parent) + " realized MACs · "
            + visited.size + " unique evaluations · " + rejected + " rejected · "
            + repairedCount + " repaired · " + offspring + " offspring/generation · "
            + switchPercent + "% operator-switch probability";
        allocation.replaceChildren(...parent.map((choice, index) => {
            const item = document.createElement("li");
            item.textContent = names[index] + ": " + operators[choice] + " at rung " + rungs[choice]
                + " (" + costs[choice] + " MACs)";
            return item;
        }));
        history.replaceChildren(...trace.map((value) => {
            const bar = document.createElement("span");
            bar.style.height = Math.max(5, 100 * value / Math.max(.01, trace[0])) + "%";
            return bar;
        }));
        history.setAttribute("aria-label", "Best synthetic error by generation: "
            + trace.map((value) => value.toFixed(2)).join(", "));
        historyText.textContent = trace.map((value, generation) =>
            "Generation " + generation + ": " + value.toFixed(2)).join(" · ");
    }

    for (const input of lab.querySelectorAll("input")) input.addEventListener("input", run);
    run();
})();


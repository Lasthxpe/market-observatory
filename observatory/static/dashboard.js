"use strict";

const byId = id => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const dollars = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"});
const money = cents => cents == null ? "—" : dollars.format(cents / 100);
const decimal = value => value == null ? "—" : value.toFixed(4);
const slotName = index => index == null ? "—" : "A" + String(index).padStart(2, "0");
const pretty = object => JSON.stringify(object, null, 2);
const colors = ["#2458d6", "#d66a15", "#018b70", "#9552d5", "#df4464",
                "#198ead", "#97760c", "#586bb0", "#6e8a28", "#964361"];
const focus = {
    secondary: "Book", auction: "Auction", secondary_history: "Book history",
    auction_history: "Auction history", wait: "Wait",
};
let run, record, frames, canvasIndex;
let slot = 0;
let venue = "Order book";
let inspect = "Decision";
let playing = false;
let playTimer, dragTimer, pending;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function slotButton(index) {
    const button = element("button", slotName(index));
    const dot = element("span", null, "dot");
    dot.style.backgroundColor = colors[index];
    button.prepend(dot);
    button.setAttribute("aria-pressed", index === slot);
    button.title = `Inspect agent ${index}`;
    button.onclick = () => chooseSlot(index);
    return button;
}

function chooseSlot(index) {
    slot = index;
    byId("agents").querySelectorAll("tr").forEach((row, i) => {
        row.classList.toggle("selected", slot === i);
        row.querySelector("button").setAttribute("aria-pressed", slot === i);
    });
    byId("legend").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", slot === i));
    drawChart();
    showAgent();
}

function overview(bids, asks) {
    const {balances, auction} = record;
    const starting = run.config.supply === "starting";
    const freeOnly = starting || run.config.supply === "staggered";
    const cash = balances.reduce((total, b) => total + b.cash, 0);
    const units = balances.reduce((total, b) => total + b.units, 0);
    const active = balances.filter(b => b.active);
    const cashless = active.filter(b => !b.cash).length;
    const conserved = units === record.issued && units + record.unissued === 1000;
    byId("cash").textContent = money(cash);
    byId("cashCheck").textContent = cash === 1000000 ? "Ledger balanced" : "Cash mismatch";
    byId("cashCheck").className = cash === 1000000 ? "bid" : "ask";
    byId("supply").textContent = `${units} / 1,000`;
    const supplyDetail = freeOnly
        ? `${number.format(record.issued - record.drops)} initial · ${number.format(record.drops)} drops`
        : `${record.drops} drops · ${record.sold} sold`;
    byId("stockCheck").textContent = conserved ? supplyDetail : "Stock mismatch";
    byId("stockCheck").className = conserved ? "" : "ask";
    byId("active").textContent = `${active.length} / ${balances.length}`;
    byId("statuses").textContent = `${cashless} cashless · ${balances.length - active.length} out`;
    byId("last").textContent = money(record.last);
    byId("spread").textContent = bids.length && asks.length
        ? `Spread ${money(asks[0].price - bids[0].price)}` : "No two-sided quote";
    byId("venue").lastElementChild.hidden = freeOnly;
    byId("auction").previousElementSibling.textContent = freeOnly ? "Free allocation" : "Primary auction";
    if (freeOnly) {
        byId("auction").textContent = starting ? "At tick 0" : "Staggered";
        byId("closes").textContent = starting
            ? `${record.issued / balances.length} units per agent`
            : `${number.format(record.unissued)} drops remaining`;
        return;
    }
    byId("auction").textContent = auction ? (auction.high ? money(auction.high) : "No bids") : "Closed";
    byId("closes").textContent = auction
        ? `${auction.lot} · closes at ${number.format(auction.close)}`
        : `${record.completed} closed · ${record.pending} pending`;
}

function showVenue() {
    const bids = record.book.filter(o => o.side === "bid");
    const asks = record.book.filter(o => o.side === "ask");
    overview(bids, asks);
    const table = element("table");
    const th = table.createTHead().insertRow();
    const body = table.createTBody();
    const info = byId("marketInfo");
    const headings = (...titles) => titles.forEach(t => th.append(element("th", t)));
    const add = (...fields) => {
        const row = body.insertRow();
        fields.forEach(field => row.insertCell().textContent = field);
        return row;
    };
    if (venue === "Order book") {
        info.textContent = `${bids.length} bids · ${asks.length} asks · 1 unit per order`;
        headings("Agent", "Bid", "Ask", "Agent");
        for (let i = 0; i < Math.max(bids.length, asks.length); i++) {
            const bid = bids[i], ask = asks[i];
            const row = add(slotName(bid?.owner), money(bid?.price), money(ask?.price), slotName(ask?.owner));
            for (const [order, col] of [[bid, 1], [ask, 2]]) {
                if (order) {
                    row.cells[col].className = order.side;
                    row.cells[col].title = `${order.order} · tick ${order.tick}`;
                }
            }
        }
    } else if (venue === "Trades") {
        headings("Tick", "Price", "Buyer", "Seller", "Taker");
        for (const frame of frames.toReversed()) {
            for (const e of frame.trades.toReversed()) {
                add(frame.tick, money(e.price), slotName(e.buyer), slotName(e.seller), slotName(e.aggressive));
            }
        }
        info.textContent = `${body.rows.length} trades in the last ${frames.length} ticks`;
    } else {
        headings("Tick", "Attempt", "Event", "Agent", "Price");
        for (const frame of frames.toReversed()) {
            for (const e of frame.auctions.toReversed()) {
                const action = e.type === "close" ? (e.high ? "sold" : "unsold") : e.type;
                add(frame.tick, e.attempt, action, slotName(e.slot ?? e.leader), money(e.price ?? e.high));
            }
        }
        info.textContent = `${record.attempts} attempts · ${record.sold} sold · ${record.pending} pending`;
    }
    const empty = venue === "Order book" ? "No resting orders" : `No activity in these ${frames.length} ticks`;
    byId("venueData").replaceChildren(body.rows.length ? table : element("p", empty, "empty"));
}

function showLedger() {
    const tbody = byId("agents");
    tbody.replaceChildren();
    const recent = frames.toReversed().find(frame => Object.keys(frame.updates).length);
    byId("updated").textContent = recent ? `Last update at tick ${recent.tick}` : "No update in view";
    record.balances.forEach((balance, index) => {
        const row = tbody.insertRow();
        row.classList.toggle("selected", slot === index);
        row.insertCell().append(slotButton(index));
        row.onclick = event => {
            if (!event.target.closest("button")) chooseSlot(index);
        };
        const agent = record.agents[index];
        const decision = agent?.decision;
        row.insertCell().textContent = money(balance.cash);
        row.insertCell().textContent = money(balance.reserved_cash);
        const units = row.insertCell();
        units.textContent = balance.units;
        units.title = `${balance.reserved_units} units reserved`;
        row.append(element("td", decision ? focus[decision.focus] : "Out", "left"));
        let action = decision?.action ?? "—";
        if (decision?.price != null) action += " " + money(decision.price);
        row.append(element("td", action, "left"));
        row.insertCell().textContent = decimal(agent?.trace?.value);
        row.insertCell().textContent = decimal(recent?.updates[index]?.loss);
    });
}

function showAgent() {
    byId("selected").textContent = `Agent ${slotName(slot)}`;
    const agent = record.agents[slot];
    const detail = byId("detail");
    if (!agent) {
        detail.textContent = "No decision for this slot.";
    } else if (inspect === "Decision") {
        detail.textContent = pretty({
            choice: agent.decision,
            memory_ticks: agent.retrieved,
            reward: record.rewards[slot],
            balance_change: record.deltas[slot],
        });
    } else if (inspect === "Input") {
        detail.textContent = pretty({private: agent.private, view: agent.view});
    } else if (inspect === "Policy") {
        detail.textContent = pretty(agent.trace);
    } else {
        const frame = frames.toReversed().find(f => f.updates[slot]);
        detail.textContent = frame ? pretty({tick: frame.tick, ...frame.updates[slot]})
            : `No optimizer update in the last ${frames.length} ticks.`;
    }
}

function dialog(title, body) {
    pause();
    byId("title").textContent = title;
    byId("full").textContent = body;
    document.querySelector("dialog").showModal();
    byId("full").scrollTop = 0;
}

function tabs(id, change) {
    const buttons = byId(id).querySelectorAll("button");
    buttons.forEach(button => button.onclick = () => {
        buttons.forEach(b => b.setAttribute("aria-pressed", b === button));
        change(button.textContent);
    });
}

tabs("venue", name => {
    venue = name;
    showVenue();
    byId("venueData").scrollTop = 0;
});
tabs("inspect", name => {
    inspect = name;
    showAgent();
    byId("detail").scrollTop = 0;
});
byId("expand").onclick = () => dialog(`${slotName(slot)} · ${inspect} · Tick ${record.tick}`, byId("detail").textContent);
byId("raw").onclick = () => record && dialog(`Tick ${record.tick}`, pretty(record));
byId("run").onclick = () => run && dialog(run.name, pretty({...run, config: {...run.config, seed: run.seed}}));

const chart = document.querySelector("canvas");
const tip = byId("tip");
let hover;

function drawChart() {
    if (!frames) return;
    const context = chart.getContext("2d");
    const {width, height} = chart.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    chart.width = width * pixelRatio;
    chart.height = height * pixelRatio;
    context.scale(pixelRatio, pixelRatio);
    context.font = "12px Segoe UI, system-ui, sans-serif";
    const metric = byId("metric").value;
    const price = metric === "last";
    const values = frames.map(f => price ? [f.last] : f[metric]);
    const points = values.flat().filter(v => v != null);
    const format = value => {
        if (price) return money(value);
        if (metric === "units") return number.format(Math.round(value));
        return (value / 10000).toFixed(precision) + "%";
    };
    tip.hidden = true;
    context.fillStyle = "#627088";
    if (!points.length) {
        canvasIndex = null;
        context.textAlign = "center";
        context.fillText("No secondary trade yet", width / 2, height / 2);
        return;
    }
    const low = Math.min(...points), high = Math.max(...points);
    const increment = Math.max(1, Math.ceil((high - low) / 4));
    const minimum = Math.max(0, low - Math.floor((increment * 4 - high + low) / 2));
    const maximum = minimum + increment * 4;
    const precision = increment >= 100 ? 2 : increment >= 10 ? 3 : 4;
    const left = context.measureText(format(maximum)).width + 16;
    const right = width - context.measureText(number.format(record.tick)).width / 2 - 6;
    const top = 12, bottom = height - 27;
    const x = i => frames.length === 1 ? right : left + i * (right - left) / (frames.length - 1);
    const y = value => bottom - (value - minimum) * (bottom - top) / (maximum - minimum);
    canvasIndex = offset => Math.max(0, Math.min(frames.length - 1,
        Math.round((offset - left) * (frames.length - 1) / (right - left))));
    context.strokeStyle = "#e1e7f0";
    context.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
        const value = minimum + increment * i;
        context.fillText(format(value), left - 10, y(value) + 4);
        context.beginPath();
        context.moveTo(left, y(value));
        context.lineTo(right, y(value));
        context.stroke();
    }
    context.textAlign = "center";
    const labels = Math.min(frames.length - 1, Math.max(1, Math.floor((right - left) / 80)));
    for (let i = 0; i <= labels; i++) {
        const index = Math.round((frames.length - 1) * i / (labels || 1));
        context.fillText(number.format(frames[index].tick), x(index), height - 5);
    }
    const indices = price ? [0] : [...colors.keys()].filter(i => i !== slot).concat(slot);
    for (const i of indices) {
        context.beginPath();
        context.strokeStyle = context.fillStyle = colors[i];
        context.lineWidth = price || i === slot ? 2.5 : 1.5;
        context.globalAlpha = price || i === slot ? 1 : .72;
        let previous;
        values.forEach((row, j) => {
            if (row[i] == null) return;
            if (previous == null) context.moveTo(x(j), y(row[i]));
            else {
                context.lineTo(x(j), y(previous));
                context.lineTo(x(j), y(row[i]));
            }
            previous = row[i];
        });
        context.stroke();
        context.beginPath();
        context.arc(right, y(previous), 3, 0, 2 * Math.PI);
        context.fill();
    }
    context.globalAlpha = 1;
    if (hover == null) return;
    const index = canvasIndex(hover);
    const row = values[index];
    const value = row[price ? 0 : slot];
    context.strokeStyle = "#75849f";
    context.lineWidth = 1;
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(x(index), top);
    context.lineTo(x(index), bottom);
    context.stroke();
    tip.textContent = `Tick ${frames[index].tick}\n${price ? "Price" : slotName(slot)}  ${value == null ? "—" : format(value)}`;
    tip.hidden = false;
    tip.style.left = (x(index) + tip.offsetWidth + 14 > width ? x(index) - tip.offsetWidth - 9 : x(index) + 9) + "px";
    tip.style.top = "10px";
}

function legend() {
    const panel = byId("legend");
    panel.replaceChildren();
    if (byId("metric").value === "last") {
        panel.textContent = "Last execution as of each tick";
    } else {
        colors.forEach((_, index) => panel.append(slotButton(index)));
    }
    drawChart();
}

chart.onpointermove = e => {
    hover = e.offsetX;
    drawChart();
};
chart.onpointerleave = () => {
    hover = null;
    drawChart();
};
chart.onclick = event => {
    if (canvasIndex) jump(frames[canvasIndex(event.offsetX)].tick);
};
byId("metric").onchange = legend;
new ResizeObserver(drawChart).observe(chart);

async function get(url, signal) {
    const response = await fetch(url, {signal});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
}

function notice(message) {
    const status = byId("notice");
    status.textContent = message;
    status.hidden = !message;
}

function pause() {
    clearTimeout(playTimer);
    playing = false;
    byId("play").classList.remove("playing");
    byId("play").setAttribute("aria-label", "Play");
}

function position(tick) {
    byId("tick").value = tick;
    byId("seek").value = tick;
    byId("back").disabled = tick <= 1;
    byId("next").disabled = tick >= run.latest;
}

async function show(tick) {
    if (!run?.latest) return;
    pending?.abort();
    pending = new AbortController();
    tick = Math.min(run.latest, Math.max(1, Math.round(tick) || 1));
    try {
        const data = await get("/api/tick/" + tick, pending.signal);
        frames = data.frames;
        record = data.record;
        const source = data.source === run.name ? "" : data.source + " · ";
        const visibility = run.config.free_visibility ? "Free current visibility" : "Paid attention";
        byId("condition").textContent = `${source}${data.mode} · ${visibility} · H = ${run.config.half_life} · Seed ${run.seed}`;
        position(tick);
        document.querySelector("main").hidden = false;
        const range = `${number.format(frames[0].tick)} – ${number.format(tick)}`;
        byId("period").textContent = record.local_tick == null
            ? `Ticks ${range}`
            : `Experience ${range} · Local tick ${number.format(record.local_tick)}`;
        showVenue();
        showLedger();
        showAgent();
        drawChart();
        notice("");
        if (tick >= run.latest) pause();
        if (playing) playTimer = setTimeout(() => show(tick + 1), 1000 / Number(byId("speed").value));
    } catch (error) {
        if (error.name === "AbortError") return;
        pause();
        notice(`Could not display tick ${tick}. ${error.message}.`);
    }
}

function jump(tick) {
    pause();
    clearTimeout(dragTimer);
    show(tick);
}

function toggle() {
    if (!record) return;
    if (playing) return pause();
    playing = true;
    byId("play").classList.add("playing");
    byId("play").setAttribute("aria-label", "Pause");
    const first = record.local_tick == null ? 1 : record.tick - record.local_tick + 1;
    show(record.tick >= run.latest ? first : record.tick + 1);
}

byId("play").onclick = toggle;
byId("back").onclick = () => record && jump(record.tick - 1);
byId("next").onclick = () => record && jump(record.tick + 1);
byId("latest").onclick = () => run && jump(run.latest);
byId("tick").onchange = event => jump(Number(event.target.value));
byId("tick").onfocus = pause;
byId("tick").onkeydown = event => {
    if (event.key === "Enter") event.target.blur();
};
byId("seek").oninput = event => {
    pause();
    pending?.abort();
    const tick = Number(event.target.value);
    position(tick);
    clearTimeout(dragTimer);
    dragTimer = setTimeout(() => show(tick), 60);
};
document.addEventListener("keydown", event => {
    if (!record || event.target.closest("input, select, button, dialog") || document.querySelector("dialog").open) return;
    if (event.code === "Space") {
        event.preventDefault();
        toggle();
    }
    if (event.code === "ArrowLeft") jump(record.tick - 1);
    if (event.code === "ArrowRight") jump(record.tick + 1);
});

async function refresh() {
    try {
        run = await get("/api/run");
        byId("name").textContent = run.name;
        byId("total").textContent = "/ " + number.format(run.latest);
        byId("tick").max = byId("seek").max = run.latest;
        if (!run.latest) notice("Waiting for the first committed tick…");
        else if (!record) await show(run.latest);
        else byId("next").disabled = record.tick >= run.latest;
    } catch (error) {
        pause();
        notice(`Cannot read the run. ${error.message}. Retrying…`);
    } finally {
        setTimeout(refresh, 3000);
    }
}

legend();
refresh();

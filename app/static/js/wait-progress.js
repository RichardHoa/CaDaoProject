// Shared wait bar for Search and QnA, paced by the server's Wait Estimate.
// The estimate is a median, so about half of requests run past it: from then
// on the countdown gives way to a soft message and the bar creeps toward 99%
// instead of freezing at "0s".
function startWaitProgress({ fill, timer, estimateMs }) {
    // A median of 0ms (very fast searches) would divide by zero below.
    estimateMs = Math.max(estimateMs, 1);
    const TICK_MS = 100;
    const ON_ESTIMATE_PCT = 90;
    const CEILING_PCT = 99;
    const started = performance.now();

    fill.style.transition = 'width 0.1s linear';
    fill.style.width = '0%';

    function render() {
        const elapsed = performance.now() - started;
        let pct;
        if (elapsed < estimateMs) {
            pct = (elapsed / estimateMs) * ON_ESTIMATE_PCT;
            if (timer) timer.textContent = Math.ceil((estimateMs - elapsed) / 1000) + 's';
        } else {
            const overrun = (elapsed - estimateMs) / estimateMs;
            pct = CEILING_PCT - (CEILING_PCT - ON_ESTIMATE_PCT) * Math.exp(-overrun);
            if (timer) timer.textContent = i18n.wait_almost_there;
        }
        fill.style.width = pct + '%';
    }

    render();
    const interval = setInterval(render, TICK_MS);

    return {
        finish() {
            clearInterval(interval);
            fill.style.transition = 'width 0.3s cubic-bezier(0.4, 0, 0.2, 1)';
            fill.style.width = '100%';
            if (timer) timer.textContent = '0s';
        },
        stop() {
            clearInterval(interval);
        },
    };
}

(() => {
    if (window.scriptsiftMotionInitialized) return;
    window.scriptsiftMotionInitialized = true;

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;
    if (reducedMotion) return;

    const cardSelector = [
        ".metric-card",
        ".info-card",
        ".result-card",
        ".xai-panel",
        '[data-testid="stMetric"]',
        '[data-testid="stVerticalBlockBorderWrapper"]',
    ].join(",");

    document.addEventListener("pointermove", (event) => {
        const card = event.target.closest(cardSelector);
        if (!card) return;

        const bounds = card.getBoundingClientRect();
        const x = ((event.clientX - bounds.left) / bounds.width) * 100;
        const y = ((event.clientY - bounds.top) / bounds.height) * 100;
        card.style.setProperty("--pointer-x", `${x}%`);
        card.style.setProperty("--pointer-y", `${y}%`);
    }, { passive: true });

    document.addEventListener("pointerover", (event) => {
        const card = event.target.closest(cardSelector);
        if (card) card.classList.add("is-hovered");
    });

    document.addEventListener("pointerout", (event) => {
        const card = event.target.closest(cardSelector);
        if (card && !card.contains(event.relatedTarget)) {
            card.classList.remove("is-hovered");
        }
    });

    document.addEventListener("pointerdown", (event) => {
        const button = event.target.closest(".stButton > button");
        if (button) button.classList.add("is-pressed");
    });

    for (const eventName of ["pointerup", "pointercancel"]) {
        document.addEventListener(eventName, () => {
            document.querySelectorAll(".stButton > button.is-pressed")
                .forEach((button) => button.classList.remove("is-pressed"));
        });
    }
})();

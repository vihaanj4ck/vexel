import reflex as rx


def logo() -> rx.Component:
    return rx.el.a(
        rx.el.span(
            rx.icon("scan-eye", class_name="h-5 w-5"),
            class_name="flex h-9 w-9 items-center justify-center rounded-lg border border-[#75e0bb]/40 bg-[#75e0bb]/10 text-[#75e0bb]",
        ),
        rx.el.span(
            "memora",
            class_name="text-lg font-semibold tracking-tight text-[#eaf5f1]",
        ),
        href="/",
        class_name="flex items-center gap-3",
    )


def nav_link(label: str, href: str) -> rx.Component:
    return rx.el.a(
        label,
        href=href,
        class_name="whitespace-nowrap text-sm font-medium text-[#9cadb2] transition-colors hover:text-[#75e0bb] focus-visible:outline-2 focus-visible:outline-[#75e0bb]",
    )


def header() -> rx.Component:
    return rx.el.header(
        rx.el.div(
            logo(),
            rx.el.nav(
                nav_link("Overview", "/"),
                nav_link("Architecture", "/architecture"),
                nav_link("Live demo", "/demo"),
                nav_link("BYOK session", "/session"),
                nav_link("Benchmarks", "/benchmarks"),
                aria_label="Main navigation",
                class_name="flex items-center gap-5 overflow-x-auto pb-1 md:gap-7 md:pb-0",
            ),
            class_name="mx-auto flex w-full max-w-7xl flex-col gap-4 px-5 py-4 md:flex-row md:items-center md:justify-between md:px-8",
        ),
        class_name="border-b border-[#243238] bg-[#0a0f12]",
    )


def footer() -> rx.Component:
    return rx.el.footer(
        rx.el.div(
            rx.el.span(
                "MEMORA / CONTEXT ENGINE",
                class_name="font-mono text-xs tracking-widest text-[#75e0bb]",
            ),
            rx.el.span(
                "Measured locally. No inferred provider savings.",
                class_name="text-xs text-[#81959b]",
            ),
            class_name="mx-auto flex w-full max-w-7xl flex-col justify-between gap-3 px-5 py-7 sm:flex-row md:px-8",
        ),
        class_name="border-t border-[#243238]",
    )


def shell(content: rx.Component) -> rx.Component:
    return rx.el.div(
        header(),
        rx.el.main(
            content,
            class_name="mx-auto w-full max-w-7xl flex-1 px-5 py-12 md:px-8 md:py-16",
        ),
        footer(),
        class_name="flex min-h-dvh flex-col bg-[#0a0f12] font-['Inter'] text-[#eaf5f1]",
    )


def eyebrow(text: str) -> rx.Component:
    return rx.el.p(
        text,
        class_name="mb-4 font-mono text-xs font-semibold uppercase tracking-[0.2em] text-[#75e0bb]",
    )


def panel(title: str, description: str, icon: str) -> rx.Component:
    return rx.el.article(
        rx.el.div(
            rx.icon(icon, class_name="h-5 w-5"),
            class_name="mb-6 flex h-10 w-10 items-center justify-center rounded-lg border border-[#75e0bb]/25 bg-[#75e0bb]/10 text-[#75e0bb]",
        ),
        rx.el.h3(title, class_name="text-lg font-semibold text-[#eaf5f1]"),
        rx.el.p(
            description, class_name="mt-3 text-sm leading-7 text-[#9cadb2]"
        ),
        class_name="rounded-xl border border-[#243238] bg-[#10191d] p-6",
    )


def page_intro(tag: str, title: str, description: str) -> rx.Component:
    return rx.el.div(
        eyebrow(tag),
        rx.el.h1(
            title,
            class_name="max-w-4xl text-4xl font-semibold tracking-tight text-[#eaf5f1] md:text-5xl",
        ),
        rx.el.p(
            description,
            class_name="mt-5 max-w-3xl text-base leading-8 text-[#9cadb2]",
        ),
        class_name="mb-10",
    )


def section_title(kicker: str, title: str, description: str) -> rx.Component:
    return rx.el.div(
        eyebrow(kicker),
        rx.el.h2(
            title,
            class_name="text-2xl font-semibold tracking-tight text-[#eaf5f1] md:text-3xl",
        ),
        rx.el.p(
            description,
            class_name="mt-3 max-w-2xl text-sm leading-7 text-[#9cadb2]",
        ),
        class_name="mb-7",
    )


def status_note(label: str, detail: str) -> rx.Component:
    return rx.el.div(
        rx.icon("info", class_name="h-4 w-4 shrink-0 text-[#f3bb6e]"),
        rx.el.p(
            rx.el.span(label, class_name="font-semibold text-[#f3bb6e]"),
            " ",
            detail,
            class_name="text-sm leading-6 text-[#b6c5c7]",
        ),
        class_name="flex items-start gap-3 rounded-lg border border-[#f3bb6e]/30 bg-[#f3bb6e]/5 p-4",
    )

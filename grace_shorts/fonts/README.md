# Fonts

`SreeKrushnadevaraya-Regular.ttf` — Telugu caption font, SIL Open Font License 1.1
(<https://scripts.sil.org/OFL>). Source: Google Fonts, "Sree Krushnadevaraya".

This folder is passed to ffmpeg's `ass` filter as `fontsdir`, so captions render the
same even on a machine where the font is not installed. libass on Windows also uses
the DirectWrite system provider, which is where `Nirmala UI` (brand overlay) comes from.

Per-font caption sizing lives in `captions.FONT_PROFILES`. libass sizes text so the
font's OS/2 win ascent + descent equals the ASS Fontsize; this font reserves 2.06 em
for that (Nirmala UI: 1.33 em), so it needs Fontsize 108 to match Nirmala UI at 62,
and lines are placed by hand at 0.78 x Fontsize instead of libass's default spacing.

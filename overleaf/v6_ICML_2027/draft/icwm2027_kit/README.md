# ICWM LaTeX template (v1.1)

International Conference on World Models (ICWM).
Revised for ICWM by Amir Zadeh. Derived from the NeurIPS 2025 template.

Using this template is optional. ICWM does not enforce a submission format, and a
submission will not be desk rejected for not using it.

The submission requirements are on the ICWM website, in the Call for Papers:
https://icwm.cc/call-for-papers/. If anything in these files differs from the
website, the website takes precedence. When in doubt, please refer to the website.

## Files

- `icwm.sty` -- the style file
- `icwm_template.tex` -- paper shell with formatting instructions and the paper checklist
- `icwm_template.pdf` -- compiled example

## Build

    pdflatex icwm_template.tex   (run twice for cross-references)

or `latexmk -pdf icwm_template.tex`.

## Options

    \usepackage{icwm}                      % submissions and camera-ready papers
    \usepackage[preprint]{icwm}            % footer reads "Preprint."
    \usepackage[position]{icwm}            % position paper footer
    \usepackage[sglblindworkshop]{icwm}    % workshop footer (+ \workshoptitle{...})
    \usepackage[nonatbib]{icwm}            % do not load natbib

ICWM review is single-blind, so there is one style for submissions and camera-ready
papers alike: author names are always shown, and there are no line numbers. Please
refer to the ICWM website for the calls that are open before using the position or
workshop footer.

## Conference details

In `icwm.sty`, following the ICWM website:

    \newcommand{\@icwmordinal}{1st}
    \newcommand{\@icwmyear}{2027}
    \newcommand{\@icwmlocation}{New York}

Still to be confirmed by the organizers: the checklist in `icwm_template.tex` refers
to an ICWM Code of Ethics and to ICWM code/data guidelines, which have no URLs yet.

## Changes in v1.1

- The conference name is "International Conference on World Models", as on the website.
- The anonymized submission mode is gone, together with its line numbers and its
  "Submitted to ... Do not distribute." footer. The style now always produces what
  v1.0 produced with `final`.
- `final` and `main` are still accepted and select this same style.
  `dblblindworkshop` was removed.
- The instructions follow the Call for Papers: nine pages for submissions and ten for
  camera-ready papers, A4 or US Letter, no anonymization. Formatting rules that the
  website does not have were removed, and the text points to the Call for Papers for
  the format requirements.
- The "Declaration of LLM usage" checklist item was removed. The Call for Papers
  places no restriction on AI tools and requires no disclosure.

## Differences from the NeurIPS 2025 style

- Conference name, footer and notice strings changed to ICWM.
- NeurIPS "dandb" and "creativeai" tracks removed; "main", "position" and the
  single-blind workshop option kept.
- Anonymized submission mode and line numbers removed.
- Page geometry, fonts, headings and floats are unchanged.

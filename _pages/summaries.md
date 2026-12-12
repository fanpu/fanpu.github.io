---
layout: page
permalink: /summaries/
title: ML Paper Summaries
description: >
nav: true
nav_order: 6
nav_title: Papers
dropdown: true
children:
  - title: Paper summaries
    permalink: /summaries/
  - title: Reading list
    permalink: /reading-list/
---

Summaries and critiques of papers (mostly in machine learning) I've read in detail. This is not a summary of
the traditional sense which will carefully go over all the major concepts in the
paper (due to time constraints); instead, it will be rather concise and only
contain the key points that I find interesting, with the expectation that the
reader already has some familiarity with the paper.

This serves to both catalog my own reading and academic progress, and may also
be of interest to others to find interesting papers to check out.

The format is inspired by the <a href="https://www.cs.cmu.edu/~15712/summaries.html">paper summaries</a> of a class I took.

{% include scripts/mathjax_macros.html %}

---

{% assign by_year = site.summaries | reverse | group_by_exp: "s", "s.date | date: '%Y'" %}
{% for y in by_year %}
<h3 class="summary-year">{{ y.name }} <span>{{ y.items | size }}</span></h3>
{% for summary in y.items %}
<div class="summary-row"><span class="summary-date">{{ summary.date | date: '%b %-d' }}</span><a href="{{ summary.url | relative_url }}">{{ summary.title }}</a></div>
{% endfor %}
{% endfor %}

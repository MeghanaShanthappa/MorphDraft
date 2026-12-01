"""Build a two-column LaTeX paper from Markdown and saved results; no inference."""
from pathlib import Path
import json, re, shutil, subprocess, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
def figures():
    s=json.loads((ROOT.parent/"research/gpu_experiment/7b_measured/summary.json").read_text())
    plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans",
                         "pdf.fonttype":42,"ps.fonttype":42})
    f,a=plt.subplots(figsize=(3.335,2.9)); a.set(xlim=(0,1),ylim=(0,1)); a.axis("off")
    labels=["Code and editing request","GPU: prefill and initial edits","CPU: learn repeated edit pattern","CPU: suggest next few tokens","GPU: verify and commit tokens"]
    ys=[.91,.73,.55,.37,.19]
    for label,y in zip(labels,ys):
        a.text(.43,y,label,ha="center",va="center",fontsize=8,bbox=dict(boxstyle="round,pad=0.5",fc="#eeeeee",ec="#333333",lw=.7))
    for y,z in zip(ys,ys[1:]):
        a.annotate("",xy=(.43,z+.06),xytext=(.43,y-.06),arrowprops=dict(arrowstyle="->",lw=.8))
    a.plot([.83,.89,.89],[.19,.19,.55],color="black",lw=.8)
    a.annotate("",xy=(.81,.55),xytext=(.89,.55),arrowprops=dict(arrowstyle="->",lw=.8))
    a.text(.96,.38,"Repeat",rotation=90,ha="center",va="center",fontsize=7)
    a.annotate("",xy=(.43,.065),xytext=(.43,.13),
               arrowprops=dict(arrowstyle="->",lw=.8))
    a.text(.43,.025,"Finish at EOS or output limit",ha="center",fontsize=7)
    f.tight_layout(pad=.3)
    f.savefig(ROOT/"control-flow.pdf",bbox_inches="tight")
    f.savefig(ROOT/"control-flow.png",dpi=220,bbox_inches="tight"); plt.close(f)
    names=list(s["cases"]); y=list(range(len(names)))
    f,a=plt.subplots(figsize=(3.335,2.6))
    for method,offset,color,label in [("heuristic",-.17,"#bbbbbb","Heuristic"),("rules",.17,"#444444","MorphDraft")]:
        ratios=[s["cases"][n]["methods"][method]["median_tokens_per_second"]/s["cases"][n]["methods"]["ngram"]["median_tokens_per_second"] for n in names]
        a.barh([i+offset for i in y],ratios,.32,color=color,label=label)
    a.set_yticks(y,names); a.invert_yaxis(); a.axvline(1,color="black",ls="--",lw=.7)
    a.set_xlim(0,2.65); a.set_xlabel("Throughput / indexed n-gram")
    a.legend(frameon=False,fontsize=7,loc="lower right")
    a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=7)
    f.tight_layout(pad=.4); f.savefig(ROOT/"case-speedups.pdf",bbox_inches="tight"); plt.close(f)
def esc(s):
    pairs={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}","×":r"\(\times\)","–":"--","—":"---","’":"'","‘":"'","“":chr(96)*2,"”":"''"}
    return "".join(pairs.get(c,c) for c in s)
def inline(s):
    tick=chr(96)
    pattern="("+tick+"[^"+tick+"]+"+tick+r"|\*\*.+?\*\*|https?://\S+|\[\d+\])"
    out=[]
    for p in re.split(pattern,s):
        if p.startswith(tick): out.append(r"\texttt{"+esc(p[1:-1])+"}")
        elif p.startswith("**"): out.append(r"\textbf{"+esc(p[2:-2])+"}")
        elif p.startswith("http"): out.append(r"\url{"+p+"}")
        elif re.fullmatch(r"\[\d+\]",p): out.append(r"\cite{r"+p[1:-1]+"}")
        else: out.append(esc(p))
    return "".join(out)
def convert(raw):
    lines=raw.splitlines(); out=[r"""\documentclass[letterpaper,twocolumn,10pt]{article}
\usepackage[letterpaper,textwidth=7in,textheight=9in,centering]{geometry}
\setlength{\columnsep}{0.33in}
\vfuzz=2pt
\usepackage{times}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{graphicx,booktabs,listings,amsmath,xcolor}
\usepackage[hyphens]{url}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype,caption}
\IfFileExists{balance.sty}{\usepackage{balance}}{\newcommand{\balance}{}}
\captionsetup{font=small,labelfont=bf}
\lstset{basicstyle=\footnotesize\ttfamily,breaklines=true,columns=fullflexible,
keepspaces=true,showstringspaces=false,frame=single,aboveskip=6pt,belowskip=6pt}
\title{\Large\bfseries """+esc(lines[0][2:])+r"""}
\author{}\date{}
\begin{document}
\maketitle
"""]; i=1; refs=False; fence=chr(96)*3
    def caption(i):
        while not lines[i].strip(): i+=1
        return inline(re.sub(r"^\*\*(?:Figure|Table) \d+\.\*\*\s*","",lines[i])),i+1
    while i<len(lines):
        l=lines[i]
        if not l.strip(): i+=1; continue
        if l.startswith("## "):
            h=re.sub(r"^\d+\s+","",l[3:]); i+=1
            if h=="Abstract": out.append(r"\section*{Abstract}")
            elif h=="References": out.append(r"\balance\begin{thebibliography}{9}"); refs=True
            else: out.append(r"\section{"+inline(h)+"}")
        elif l.startswith("### "):
            if l.startswith("### 3.2 "):
                out.append(r"\par\ifdim\dimexpr\pagegoal-\pagetotal\relax<120pt\newpage\fi")
            out.append(r"\subsection{"+inline(re.sub(r"^\d+\.\d+\s+","",l[4:]))+"}"); i+=1
        elif l.startswith(fence):
            buf=[]; i+=1
            while not lines[i].startswith(fence): buf.append(lines[i]); i+=1
            out.extend([r"\begin{lstlisting}","\n".join(buf),r"\end{lstlisting}"]); i+=1
        elif l.startswith("!["):
            path=re.fullmatch(r"!\[[^\]]+\]\(([^)]+)\)",l)[1]; cap,i=caption(i+1)
            out.extend([r"\begin{figure}[t]\centering",r"\includegraphics[width=\columnwidth]{"+path+"}",r"\caption{"+cap+"}",r"\end{figure}"])
        elif l.startswith("|"):
            rows=[]
            while i<len(lines) and lines[i].startswith("|"):
                cells=[c.strip() for c in lines[i].strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?",c) for c in cells): rows.append(cells)
                i+=1
            cap,i=caption(i)
            out.extend([r"\begin{table}[t]\centering\small",r"\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{lrrr}\toprule"])
            for j,row in enumerate(rows):
                out.append(" & ".join(inline(c) for c in row)+r" \\")
                if j==0: out.append(r"\midrule")
            out.extend([r"\bottomrule\end{tabular}",r"\caption{"+cap+"}",r"\end{table}"])
        else:
            buf=[l]; i+=1
            while i<len(lines) and lines[i].strip(): buf.append(lines[i]); i+=1
            text=" ".join(buf)
            if refs:
                m=re.match(r"\[(\d+)\]\s+(.*)",text)
                out.append(r"\bibitem{r"+m[1]+"} "+inline(m[2]))
            else: out.append(inline(text)+"\n")
    if refs: out.append(r"\end{thebibliography}")
    return "\n".join(out+[r"\end{document}"])
def main():
    figures(); raw=(ROOT/"manuscript.md").read_text()
    (ROOT/"MorphDraft-paper.tex").write_text(convert(raw))
    with tempfile.TemporaryDirectory(prefix="morphdraft-tex-") as build:
        cmd=["pdflatex","-interaction=nonstopmode","-halt-on-error","-output-directory",build,"MorphDraft-paper.tex"]
        for _ in range(2):
            r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=120)
            if r.returncode: raise RuntimeError(r.stdout[-6500:])
        log=(Path(build)/"MorphDraft-paper.log").read_text()
        warnings=[l for l in log.splitlines() if "Overfull" in l or "undefined" in l.lower()]
        if warnings: raise RuntimeError("\n".join(warnings))
        shutil.copy2(Path(build)/"MorphDraft-paper.pdf",ROOT/"MorphDraft-paper.pdf")
    import fitz
    doc=fitz.open(ROOT/"MorphDraft-paper.pdf")
    for i,p in enumerate(doc): p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(ROOT/f"preview-{i+1}.png")
    print(json.dumps(dict(pages=len(doc),words=len(raw.split()),pdf_bytes=(ROOT/"MorphDraft-paper.pdf").stat().st_size)))
if __name__=="__main__": main()

% scholium.cls: a research paper in the Scholium design language. Compile with XeLaTeX.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{scholium}[2026/12/22 v0.2 Scholium research paper]
\newif\ifsc@white \DeclareOption{white}{\sc@whitetrue}
\newif\ifsc@num \DeclareOption{numbered}{\sc@numtrue}   % number subsections too, when the text refers to them
\newif\ifsc@lines \DeclareOption{lines}{\sc@linestrue}   % line numbers, for review
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}\ProcessOptions\relax
\LoadClass[11pt]{article}
\RequirePackage[letterpaper,left=0.95in,textwidth=5in,top=0.85in,bottom=0.85in,marginparsep=0.3in,marginparwidth=1.5in,footskip=0.4in]{geometry}
\RequirePackage{amsmath,mathtools}
\RequirePackage{fontspec}\RequirePackage[math-style=ISO]{unicode-math}
\RequirePackage{microtype,xcolor,colortbl,array,graphicx,titlesec,enumitem,fancyhdr,caption,marginnote,ragged2e,etoolbox,tikz}
\RequirePackage[numbers,sort&compress]{natbib}
\RequirePackage[hidelinks]{hyperref}\RequirePackage{xurl}
% ---- fonts, from the fonts folder
\setmainfont{LibertinusSerif}[Path=fonts/,Extension=.otf,UprightFont=*-Regular,ItalicFont=*-Italic,BoldFont=*-Semibold,BoldItalicFont=*-SemiboldItalic,Numbers=OldStyle]
\setsansfont{HankenGrotesk}[Path=fonts/,Extension=.ttf,UprightFont=*-Regular,BoldFont=*-SemiBold]
\newfontfamily\sc@title{HankenGrotesk-Bold}[Path=fonts/,Extension=.ttf,LetterSpace=-2]
\setmonofont{CommitMono}[Path=fonts/,Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,Scale=0.86]
\setmathfont{LibertinusMath-Regular.otf}[Path=fonts/]
\newfontfamily\sc@caps{LibertinusSerif-Regular}[Path=fonts/,Extension=.otf,Letters={SmallCaps,UppercaseSmallCaps},Numbers=OldStyle,LetterSpace=5]
\newcommand\sclining{\addfontfeatures{Numbers={Lining,Tabular}}}
% ---- colors
\definecolor{scpaper}{HTML}{F5F5F1}\definecolor{scink}{HTML}{1B1D23}\definecolor{scmuted}{HTML}{5A5F6A}\definecolor{scrule}{HTML}{C5C8CE}
\definecolor{scaccent}{HTML}{5B2A6E}\definecolor{scslate}{HTML}{E3E9EF}\definecolor{scplumwash}{HTML}{DFD6E1}\definecolor{scgraphite}{HTML}{8C9099}
\ifsc@white\else\pagecolor{scpaper}\fi \AtBeginDocument{\color{scink}}
% ---- text
\linespread{1.17}\setlength\parindent{0pt}\setlength\parskip{7pt plus 1pt}
\clubpenalty=10000 \widowpenalty=10000 \displaywidowpenalty=10000 \emergencystretch=1.5em \raggedbottom\frenchspacing
\setlist{leftmargin=14pt,itemsep=3pt,topsep=0pt,parsep=0pt}
\titleformat\section{\raggedright\hyphenpenalty10000 \sffamily\bfseries\fontsize{13.5}{17}\selectfont}{\textcolor{scaccent}{\thesection}}{6pt}{}
\titlespacing*\section{0pt}{13pt plus 3pt}{0pt}
\titleformat\subsection{\raggedright\hyphenpenalty10000 \sffamily\bfseries\fontsize{11}{14}\selectfont}{\ifsc@num\textcolor{scaccent}{\thesubsection}\hspace{6pt}\fi}{0pt}{}\titlespacing*\subsection{0pt}{6pt plus 2pt}{-2pt}
\setcounter{secnumdepth}{1}\ifsc@num\setcounter{secnumdepth}{2}\fi
\pretocmd\appendix{\par}{}{}
% ---- running foot
\pagestyle{fancy}\fancyhf{}\renewcommand\headrulewidth{0pt}
\fancyfootoffset[R]{1.8in}\fancyfoot[R]{\fontsize{9}{11}\selectfont\color{scmuted}\thepage}\fancyfoot[L]{\fontsize{9}{11}\selectfont\color{scmuted}\@shorttitle}
\fancypagestyle{plain}{\fancyhf{}}
% ---- captions, figures, tables
\DeclareCaptionFormat{sc}{\fontsize{9.3}{12.8}\selectfont\color{scmuted}#1#2#3\par}
\DeclareCaptionLabelFormat{sc}{\textcolor{scink}{\sc@caps #1 #2.}}
\captionsetup{format=sc,labelformat=sc,labelsep=space,justification=justified,singlelinecheck=off,skip=5pt}\captionsetup[table]{position=top}
\setlength\textfloatsep{16pt plus 3pt}\setlength\floatsep{14pt}\setlength\intextsep{12pt}
\renewcommand\topfraction{.9}\renewcommand\bottomfraction{.8}\renewcommand\textfraction{.08}\renewcommand\floatpagefraction{.75}
\newsavebox\sc@box
\newenvironment{widefigure}[1][tb]{\begin{figure}[#1]\begin{lrbox}\sc@box\begin{minipage}{6.8in}\captionsetup{width=6.8in}}{\end{minipage}\end{lrbox}\makebox[\textwidth][l]{\usebox\sc@box}\end{figure}}
\newenvironment{widetable}[1][tb]{\begin{table}[#1]\begin{lrbox}\sc@box\begin{minipage}{6.8in}\captionsetup{width=6.8in}}{\end{minipage}\end{lrbox}\makebox[\textwidth][l]{\usebox\sc@box}\end{table}}
\setlength\arrayrulewidth{.5pt}\arrayrulecolor{scrule}\renewcommand\arraystretch{1.28}\setlength\tabcolsep{5pt}
% columns: L and R take their full width, padding included, so the widths of a table add up to 5 in or 6.8 in
\newcolumntype{L}[1]{>{\RaggedRight\arraybackslash}p{\dimexpr#1-2\tabcolsep}}
\newcolumntype{R}[1]{>{\RaggedLeft\arraybackslash}p{\dimexpr#1-2\tabcolsep}}
\newcommand\sc@ink{\noalign{\global\arrayrulewidth=.75pt}\arrayrulecolor{scink}\hline\noalign{\global\arrayrulewidth=.5pt}\arrayrulecolor{scrule}}
\newcommand\tophead{\sc@ink\rowcolor{scslate}}      % opens a table; the next row is its heads
\newcommand\foot{\sc@ink}                          % closes it
\newcommand\subject{\rowcolor{scplumwash}}         % a row the paper is about; put \main around the name of the main one
\newcommand\main[1]{{\sffamily\bfseries\fontsize{9}{12}\selectfont #1}}
\newcommand\targetrule{\noalign{\global\arrayrulewidth=.75pt}\arrayrulecolor{scgraphite}\hline\noalign{\global\arrayrulewidth=.5pt}\arrayrulecolor{scrule}}  % under ordinary practice, the first row
\newcommand\head[1]{\textcolor{scmuted}{\sc@caps\fontsize{10}{12}\selectfont #1}}
\newcommand\key[1]{{\sffamily\fontsize{9}{12}\selectfont #1}}
\AtBeginEnvironment{tabular}{\fontsize{9.6}{12.4}\selectfont\sclining}\AtBeginEnvironment{tabular*}{\fontsize{9.6}{12.4}\selectfont\sclining}
% ---- margin notes, statements, links
\newcommand\side[1]{\marginnote{\RaggedRight\fontsize{8.8}{12.1}\selectfont\color{scmuted}#1}}
\newenvironment{sc@block}[1]{\par\addvspace{8pt}{\color{scink}\hrule height .75pt}\nobreak\vskip 5pt{\sffamily\bfseries\fontsize{9}{12}\selectfont #1}\enspace\ignorespaces}{\par\nobreak\vskip 5pt{\color{scrule}\hrule height .5pt}\addvspace{9pt}}
\newcounter{statement}
\newcommand\newstatement[2]{\newenvironment{#1}[1][]{\refstepcounter{statement}\begin{sc@block}{#2 \thestatement\ifx\relax##1\relax\else\ (##1)\fi.}}{\end{sc@block}}}
\newstatement{theorem}{Theorem}\newstatement{lemma}{Lemma}\newstatement{definition}{Definition}\newstatement{proposition}{Proposition}
\newenvironment{proof}{\par{\itshape Proof.}\enspace}{\hfill\tikz[baseline=0]\fill[scink](0,0)rectangle(5pt,5pt);\par}
\newcommand\sc@glyph{\hspace{.18em}\tikz[x=.065em,y=.065em,baseline=-.3em]{\begin{scope}[rotate=45,rounded corners=.115em]\draw[scaccent,line width=.1em](-5.1,-1.9)rectangle++(5.9,3.8);\draw[scaccent,line width=.1em](-.8,-1.9)rectangle++(5.9,3.8);\end{scope}}\hspace{.1em}}
\newcommand\link[2]{\href{#1}{\textcolor{scaccent}{#2}\sc@glyph}}
\newcommand\lead[1]{\textcolor{scink}{\bfseries #1}}                  % the claim that opens a caption, or the letter of a panel
\newcommand\runin[1]{{\sffamily\bfseries\fontsize{9.6}{12}\selectfont #1.}\enspace}      % opens a paragraph with its subject
\newcommand\aff[1]{\textsuperscript{#1}}                       % marks beside an author, and before each affiliation
% ---- title
\newcommand\@shorttitle{}\newcommand\shorttitle[1]{\renewcommand\@shorttitle{#1}}
\newcommand\@kind{Preprint}\newcommand\kind[1]{\renewcommand\@kind{#1}}
\newcommand\@affil{}\newcommand\affiliations[1]{\renewcommand\@affil{#1}}
\AtBeginDocument{\suppressfloats[t]}
\newcommand\sc@mark{\tikz[x=.5pt,y=-.5pt,baseline=-14pt]{\fill[scmarkmid](20,3)--(33,16)--(20,37)--(7,16);\fill[scmarklight](20,3)--(20,19)--(7,16);\fill[scmarkfacet](20,3)--(33,16)--(20,19);\fill[scmarkdark](33,16)--(20,37)--(20,19);}}
\definecolor{scmarkmid}{HTML}{8C56A6}\definecolor{scmarklight}{HTML}{C9A9D8}\definecolor{scmarkfacet}{HTML}{3F7366}\definecolor{scmarkdark}{HTML}{4A1F5C}
\renewcommand\maketitle{\thispagestyle{plain}\begingroup\parskip0pt
 \sc@mark\hspace{4pt}{\fontsize{10.5}{13}\selectfont\color{scmuted}\sc@caps\MakeLowercase{\@kind} · \MakeLowercase{\@date}}\par\vskip 12pt
 {\raggedright\hyphenpenalty10000 \sc@title\fontsize{23}{26}\selectfont\@title\par}\vskip 9pt
 {\raggedright\hyphenpenalty10000 \sffamily\fontsize{11}{15}\selectfont\@author\par}\vskip 3pt
 {\raggedright\hyphenpenalty10000 \fontsize{9.3}{12.8}\selectfont\color{scmuted}\@affil\par}\vskip 12pt\endgroup}
\renewenvironment{abstract}{\begin{sc@block}{Abstract}}{\end{sc@block}}
% ---- references
\renewcommand\bibfont{\fontsize{8.8}{11.8}\selectfont\RaggedRight}\setlength\bibsep{4pt}\setlength\bibhang{16pt}
\RequirePackage{multicol,changepage}
% references run in two columns over the full width, margin included
\renewcommand\bibsection{}\setlength\columnsep{18pt}
\AtBeginEnvironment{thebibliography}{\section*{References}\begin{adjustwidth}{0pt}{-1.8in}\begin{multicols}{2}}
\AtEndEnvironment{thebibliography}{\end{multicols}\end{adjustwidth}}
\renewcommand\@biblabel[1]{\textcolor{scmuted}{#1}}
\ifsc@lines\RequirePackage{lineno}\renewcommand\linenumberfont{\sffamily\fontsize{7}{7}\selectfont\color{scmuted}}\AtBeginDocument{\linenumbers}\fi

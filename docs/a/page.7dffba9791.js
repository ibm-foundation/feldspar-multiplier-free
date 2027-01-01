{// One document in several forms: each file opens as one of them and can hold the others. The reader keeps the place.
const Forms=(()=>{const N={page:'Web page',slides:'Slides',pages:'Paper (PDF)',poster:'Poster (PDF)'},root=document.documentElement,now=root.dataset.form;
let F=window.SCHOLIUM;const held=[...document.querySelectorAll('script[data-form]')];
if(!F||F.own===now){const at=F?.at;F=window.SCHOLIUM={own:now,self:'<!doctype html>'+root.outerHTML,has:{},at};held.forEach(s=>F.has[s.dataset.form]=s.dataset.at?{at:s.dataset.at}:s.textContent)}
const open=async b=>new Uint8Array(await new Response(new Blob([Uint8Array.from(atob(b),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
const write=t=>{document.open();document.write(t);document.close()};
const as=async(k,at='')=>{const o=F.has[k];if(typeof o==='object'){location.href=o.at+(at?(k==='slides'?'#at=':k==='page'?'#':'#section=')+encodeURIComponent(at):'');return}if(k==='pages'||k==='poster'){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([await open(F.has[k])],{type:'application/pdf'}));a.target='_blank';a.rel='noopener';a.click();return}
const t=k===F.own?F.self:new TextDecoder().decode(await open(F.has[k]));F.at=at;try{history.replaceState(null,'',k===F.own?(k==='page'&&at?'#'+at:location.pathname+location.search):'#as='+k+'/'+at)}catch{}write(t)};
const at=F.at||(/^#at=(.+)$/.exec(location.hash)||[]).map(decodeURIComponent)[1]||'';F.at='';
// Loaded again, it shows the form that was shown
const m=now===F.own&&!at&&!F.back&&/^#as=(\w+)\/?(.*)$/.exec(location.hash);if(m&&F.has[m[1]]&&m[1]!=='pages'&&m[1]!=='poster')as(m[1],decodeURIComponent(m[2]));F.back=1;
return{at,as,now,own:F.own,fill(box,place){const all=Object.keys(N).filter(k=>k===F.own||F.has[k]);box.hidden=all.length<2;box.querySelector('div').replaceChildren(...all.map(k=>{const b=document.createElement('button');b.textContent=N[k];b.setAttribute('role','radio');b.setAttribute('aria-checked',k===now);b.onclick=()=>{if(k!==now)as(k,place())};return b}))}}})();

// What is being looked at stays where it is when the page changes size, or when something above it grows. The anchor is a
// letter of the text or a point of a figure, at the reading line or where the page was last touched. It is taken when the
// reader scrolls or touches, and put back before the new layout is painted.
(()=>{const main=document.querySelector('main'),LINE=1/3;if(!main)return;document.documentElement.style.overflowAnchor='none';
let a=null,w=innerWidth,mine=null,until=0;
const caret=(x,y)=>{if(document.caretPositionFromPoint){const p=document.caretPositionFromPoint(x,y);return p&&[p.offsetNode,p.offset]}const r=document.caretRangeFromPoint?.(x,y);return r&&[r.startContainer,r.startOffset]};
const letter=(n,o)=>{const r=document.createRange();o=Math.min(o,n.length);r.setStart(n,Math.max(0,o-(o===n.length?1:0)));r.setEnd(n,Math.min(n.length,o+1));const b=r.getClientRects()[0];return b&&b.height?b:null};
// A drawing is its figure without the caption, whichever of its layouts is shown
const plate=f=>{const b=f.getBoundingClientRect(),c=f.querySelector('figcaption')?.getBoundingClientRect();return{top:b.top,height:Math.max(1,(c&&c.height?c.top:b.bottom)-b.top)}};
const find=(x,y)=>{const e=document.elementFromPoint(x,y);if(!e||!main.contains(e)||e.closest('.by-scroll,[data-keeps]'))return null;
// What is pressed may change its words, and stays under the hand all the same
const press=e.closest('label,button');if(press){const b=press.getBoundingClientRect();return{s:press,k:(y-b.top)/b.height,y}}
if(!e.closest('svg')){const c=caret(x,y);if(c&&c[0].nodeType===3&&main.contains(c[0])&&c[0].data.trim()){const b=letter(...c);if(b&&b.top<=y+14&&b.bottom>=y-14)return{n:c[0],o:c[1],y:b.top}}}
const f=e.closest('figure');if(f){const p=plate(f);if(y>=p.top&&y<=p.top+p.height)return{f,k:(y-p.top)/p.height,y}}
const s=e.closest('pre,table,svg,h1,h2,h3,p,li,aside');if(s&&main.contains(s)){const b=s.getBoundingClientRect();return{s,k:(y-b.top)/b.height,y}}return null};
const take=(y=innerHeight*LINE,x)=>{w=innerWidth;mine=null;if(scrollY<=2&&x===undefined){a={top:1};return}const m=main.getBoundingClientRect();
for(const d of[0,10,-10,20,-20,32,-32,46,-46,64,-64,90,-90])for(const u of x===undefined?[.3,.1,.55,1.25]:[(x-m.left)/m.width]){const t=find(m.left+m.width*u,y+d);if(t){t.part=t.y/innerHeight;a=t;return}}
// Nothing to hold on to, or something that keeps its own place: an anchor from before would pull the page back
a=null};
const now=()=>{if(a.n)return a.n.isConnected?letter(a.n,a.o)?.top:undefined;if(a.f){const p=plate(a.f);return p.top+a.k*p.height}const b=a.s.getBoundingClientRect();return b.height?b.top+a.k*b.height:undefined};
const put=()=>{if(!main.isConnected)return;if(!a){w=innerWidth;return}if(a.top){if(scrollY>0&&innerWidth!==w)scrollTo({top:0,behavior:'instant'});w=innerWidth;return}
// With a new width it keeps its share of the height, as when a phone is turned; otherwise its place
const y=now();if(y===undefined)return;const by=y-(innerWidth!==w?a.part*innerHeight:a.y);if(innerWidth!==w){a.y=a.part*innerHeight;w=innerWidth}if(Math.abs(by)>.5)scrollTo({top:scrollY+by,behavior:'instant'});mine=scrollY;until=performance.now()+150};
// A page that changes size scrolls by itself. Only when it has come to rest is a scroll the reader's own
let wait=0;const look=()=>{wait=0;const left=until-performance.now();if(left>0||innerWidth!==w){wait=setTimeout(look,Math.max(30,left+5));return}if(mine===null||Math.abs(scrollY-mine)>=2)take()};
addEventListener('scroll',()=>{if(!wait)wait=setTimeout(look,16)},{passive:true});
// What was touched stays under the hand, though what it opens is above the reading line
main.addEventListener('pointerdown',e=>take(e.clientY,e.clientX),{passive:true});main.addEventListener('focusin',e=>{const b=e.target.getBoundingClientRect(),y=b.top+Math.min(b.height,innerHeight)/2;if(e.target.matches(':focus-visible')&&y>0&&y<innerHeight)take(y,b.left+b.width/2)});
// Tables that move sideways keep their share too
const side=[...document.querySelectorAll('main *')].filter(e=>/auto|scroll/.test(getComputedStyle(e).overflowX)).map(e=>({e,k:0,c:e.clientWidth}));side.forEach(s=>s.e.addEventListener('scroll',()=>{if(s.e.clientWidth===s.c)s.k=s.e.scrollLeft/Math.max(1,s.e.scrollWidth-s.e.clientWidth)},{passive:true}));
new ResizeObserver(()=>{side.forEach(s=>{if(s.e.clientWidth!==s.c){s.c=s.e.clientWidth;s.e.scrollLeft=s.k*(s.e.scrollWidth-s.c)}});put()}).observe(main);
// The text can keep its width when the page does not
addEventListener('resize',()=>requestAnimationFrame(()=>{if(innerWidth!==w)put()}));
addEventListener('load',()=>requestAnimationFrame(()=>take()));addEventListener('hashchange',()=>requestAnimationFrame(()=>take()));
// What is pulled wider keeps its top where it is
addEventListener('scholium:hold',e=>{const y=e.detail.getBoundingClientRect().top;a={s:e.detail,k:0,y,part:y/innerHeight}})})();

(()=>{const nav=document.querySelector('nav.side')||document.querySelector('nav.top');if(!nav)return;
const links=[...nav.querySelectorAll('a')],heads=links.map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
// It scrolls by itself, and its edges fade where it goes on
let own=0;const ends=()=>{nav.classList.toggle('above',nav.scrollTop>2);nav.classList.toggle('below',nav.scrollTop+nav.clientHeight<nav.scrollHeight-2);
// The rule at its side is its scroll line: ink where it is in view
const h=nav.clientHeight,k=h/nav.scrollHeight,s=nav.style;s.setProperty('--part',k<.995?h*k+'px':'0px');s.setProperty('--from',nav.scrollTop*k+'px')};nav.addEventListener('scroll',ends,{passive:true});nav.addEventListener('touchmove',()=>own=performance.now()+4000,{passive:true});nav.addEventListener('pointerleave',()=>own=performance.now()+1500);
// Marks the section that is being read, and shows the entries under it
const mark=()=>{let k=0;heads.forEach((h,i)=>{if(h.getBoundingClientRect().top<innerHeight*.3)k=i});let main=k;while(main>0&&links[main].classList.contains('sub'))main--;let head=-1;
links.forEach((a,i)=>{if(!a.classList.contains('sub'))head=i;a.classList.toggle('open',head===main);i===k?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current')});
// A list longer than the window goes along with the reader, but not while a hand is on it
if(nav.classList.contains('side')&&nav.scrollHeight>nav.clientHeight+2&&!nav.matches(':hover,:focus-within')&&performance.now()>own){const a=links[k],t=a.offsetTop-(a.offsetParent===nav?0:nav.offsetTop);if(t<nav.scrollTop+40||t>nav.scrollTop+nav.clientHeight-70)nav.scrollTop=t-nav.clientHeight/2}ends()};
let wait=0;addEventListener('scroll',()=>{if(!wait)wait=requestAnimationFrame(()=>{wait=0;mark()})},{passive:true});mark();
// On a narrow page a heading opens the contents under it, and the text moves down
document.querySelectorAll('h2[id]').forEach(h=>{const b=document.createElement('button');b.append(...h.childNodes);h.append(b);b.setAttribute('aria-expanded','false');b.onclick=()=>{if(innerWidth>=1280)return;const old=h.nextElementSibling;
if(old&&old.className==='here'){old.remove();b.setAttribute('aria-expanded','false');return}document.querySelectorAll('nav.here').forEach(n=>n.remove());const n=nav.cloneNode(true);n.className='here';n.querySelectorAll('a').forEach(a=>{a.addEventListener('click',()=>{n.remove();b.setAttribute('aria-expanded','false')})});h.after(n);b.setAttribute('aria-expanded','true')}});
})();

// A story: its figure stays, its steps go by. Scrolling, buttons or time drives it. Whoever touches it takes over from time
(()=>{const calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
document.querySelectorAll('.story').forEach(s=>{const beats=[...s.querySelectorAll('.beat')],box=s.querySelector('.live'),stage=s.querySelector('.stage');let k=-1,by='',timer=0,playing=false,seen=false,began=0;
const drive=document.createElement('div');drive.className='drive';const ring=document.createElement('button');ring.className='ring';ring.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="9" pathLength="1"/></svg>';const wind=p=>ring.style.setProperty('--done',p);const make=(w,l,f)=>{const b=document.createElement('button');b.textContent=w;b.setAttribute('aria-label',l);b.onclick=f;drive.append(b);return b};
const back=make('\u2190','Back',()=>{stop();go(k-1)}),on=make('\u2192','Next',()=>{stop();go(k+1)}),where=document.createElement('span');drive.append(where,ring);ring.setAttribute('aria-label','Next step');ring.onclick=()=>{if(by==='scroll')leap(Math.min(beats.length,k+1));else{stop();go(k+1)}};const play=make('Play','Play',()=>{if(playing)stop();else{if(k===beats.length-1)go(0);start()}});where.setAttribute('aria-live','polite');
// The words of a step stand on a plane above the figure, in the clear space that is nearest to what they are about, and the arrows in
// a clear space of their own that is the same for every step. Where there is none, both stand under the figure
const tale=s.querySelector('.tale');const seat=()=>{if(!box?.space||by==='still'||k<0)return;s.classList.add('chips','chip');const o=pin.getBoundingClientRect(),b=box.getBoundingClientRect(),dx=b.left-o.left,dy=b.top-o.top,set=(e,p)=>{e.style.left=p.x+dx+'px';e.style.top=p.y+dy+'px'};
const own=by==='scroll',n=own?{x:0,y:0}:box.space(drive.offsetWidth,drive.offsetHeight,{corner:true});s.classList.toggle('chips',!!n);if(!n){s.classList.remove('chip');drive.style.cssText='';tale.style.width='';return}if(!own)set(drive,n);const keep=own?undefined:{x:n.x,y:n.y,w:drive.offsetWidth,h:drive.offsetHeight};
let at=null;const words=document.createRange();for(const w of own?[21,18.5,24,16.5,15]:[15,12.5,18,10.5,8.5]){tale.style.width=w+'rem';const c=getComputedStyle(tale),left=beats[k].getBoundingClientRect().left;tale.style.width=Math.ceil((own?beats[k].getBoundingClientRect().left-tale.getBoundingClientRect().left-parseFloat(c.paddingLeft):0)+Math.max(own?hint.offsetWidth:0,...[...beats[k].querySelectorAll('p,li')].flatMap(e=>{words.selectNodeContents(e);return[...words.getClientRects()].map(r=>r.right-left)}))+parseFloat(c.paddingLeft)+parseFloat(c.paddingRight))+1+'px';at=box.space(tale.offsetWidth,tale.offsetHeight,{avoid:keep});if(at)break}
s.classList.toggle('chip',!!at);if(at){set(tale,at);tale.classList.remove('land');void tale.offsetWidth;tale.classList.add('land')}else{tale.style.width='';tale.style.left=tale.style.top=''}};
const go=n=>{n=Math.max(0,Math.min(beats.length-1,n));if(n===k)return;k=n;beats.forEach((b,i)=>b.classList.toggle('now',i===k));back.disabled=k===0;on.disabled=k===beats.length-1;where.textContent=k+1+' of '+beats.length;hint.textContent=k===beats.length-1?'scroll to go on':'scroll to advance';if(box){box.beat=by==='still'?{}:beats[k].dataset;box.show?.();seat()}};
// As long as it takes to read the step, and to look
const long=()=>Math.max(3200,beats[k].textContent.trim().split(/\s+/).length*270+1400);
const tick=()=>{timer=0;if(!playing)return;const p=Math.min(1,(performance.now()-began)/long());wind(p);if(p>=1){if(k===beats.length-1){stop();play.textContent='Again';return}go(k+1);began=performance.now()}timer=requestAnimationFrame(tick)};
const start=()=>{playing=true;if(box)box.busy=true;s.classList.add('playing');play.textContent='Pause';play.setAttribute('aria-label','Pause');began=performance.now();if(!timer)timer=requestAnimationFrame(tick)};
const stop=()=>{playing=false;if(box)box.busy=false;s.classList.remove('playing');play.textContent='Play';play.setAttribute('aria-label','Play');wind(0)};let took=false;
// By scrolling, the page stalls: the figure and its words stand still while the reader scrolls on, and a ring winds. When it is full the
// next step comes, and after the last the page goes on. It is the page's own scrolling, so going back unwinds it
let idle=0;const pin=document.createElement('div'),hint=document.createElement('em');hint.className='hint';pin.className='pin';let each=0,rest=0,part=0,wait=0;
const place=()=>{each=Math.max(230,Math.min(380,innerHeight*.38));const bar=document.querySelector('header.site')?.offsetHeight||0,tall=pin.offsetHeight;rest=Math.max(bar+10,(innerHeight-tall)/2);pin.style.top=rest+'px';s.style.height=tall+each*beats.length+'px'};
const look=()=>{if(by!=='scroll'||wait)return;part=Math.max(0,Math.min(beats.length,(rest-s.getBoundingClientRect().top)/each));const n=Math.min(beats.length-1,Math.floor(part+.001));go(n);wind(part-n);
// The words stand whole while they are read, and fade to half as the reader scrolls away from them, to the next or off the page
const r=s.getBoundingClientRect(),off=Math.max(0,r.top-rest,rest-r.top-each*beats.length)/(innerHeight*.35),next=n<beats.length-1?(part-n-.6)/.4:0;tale.style.opacity=1-.5*Math.min(1,Math.max(0,off,next));if(n>=2)hint.classList.toggle('known',n<beats.length-1);clearTimeout(idle);idle=setTimeout(()=>hint.classList.remove('known'),2500)};
const leap=n=>scrollTo({top:scrollY+s.getBoundingClientRect().top-rest+(n+.02)*each,behavior:'instant'});
const fit=()=>{const was=by==='scroll'?part:0;let to=s.dataset.by;s.classList.add('by-scroll');if(!pin.isConnected){s.prepend(pin);pin.append(stage,tale)}
// What stands still has to be seen whole
const bar=document.querySelector('header.site')?.offsetHeight||0;if(to==='scroll'){s.classList.remove('chips','chip');tale.style.cssText='';const need=box?stage.offsetHeight+(innerWidth<600?tale.offsetHeight+60:0):pin.offsetHeight;if(need>innerHeight-bar-16)to=s.dataset.alt}
if(to==='time'&&calm)to='step';const n=Math.max(0,k),same=to===by;s.classList.toggle('by-scroll',to==='scroll');if(!same){if(by)s.classList.remove('by-'+by);by=to;s.classList.add('by-'+by)}s.classList.remove('chips','chip');tale.style.cssText='';drive.style.cssText='';if(by==='still')drive.remove();else if(by==='scroll'){tale.append(drive,hint)}else{pin.append(drive);hint.remove()}
play.style.display=by==='time'?'':'none';back.style.display=on.style.display=by==='scroll'?'none':'';ring.style.display=by==='step'?'none':'';if(by!=='scroll'){s.style.height=pin.style.top=''}
k=-1;go(n);if(by==='scroll'){place();const r=s.getBoundingClientRect();if(was>0&&was<beats.length){scrollTo({top:scrollY+r.top-rest+was*each,behavior:'instant'});dispatchEvent(new CustomEvent('scholium:hold',{detail:s}))}look()}};
fit();addEventListener('resize',()=>{clearTimeout(wait);wait=setTimeout(()=>{wait=0;fit()},60)});addEventListener('scroll',look,{passive:true});addEventListener('scholium:drawn',()=>setTimeout(()=>{fit()}));
s.addEventListener('keydown',e=>{if(by!=='step'&&by!=='time'||e.target.closest('.live'))return;if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();stop();took=true;go(k+(e.key==='ArrowRight'?1:-1))}});
stage.addEventListener('pointerdown',()=>{took=true;stop()});drive.addEventListener('click',()=>took=true);
new IntersectionObserver(l=>{seen=l[0].isIntersecting;if(by!=='time')return;if(seen&&!took&&!playing&&play.textContent!=='Again')start();else if(!seen&&playing)stop()},{threshold:.6}).observe(stage)})})();
// A page on a screen of another size, shown in this one. The frame is what is that wide: pull its edge, and a phone becomes a tablet
(()=>{const KINDS={phone:['Phone',390,844],foldable:['Foldable',690,828],tablet:['Tablet',820,1180],laptop:['Laptop',1280,800],room:['Room',1280,720]},calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
const kind=(w,h)=>w<560?'phone':w<760?'foldable':w<1080?'tablet':'laptop';
document.querySelectorAll('.screen[data-on]').forEach(s=>{const list=s.dataset.on.split(' '),dev=s.querySelector('.device'),f=dev.querySelector('iframe');if(!f)return;let w=0,h=0,k=1,name='';
const picks=document.createElement('div');picks.className='picks';const buttons=list.map(n=>{const b=document.createElement('button');b.textContent=KINDS[n][0];b.onclick=()=>take(n);picks.append(b);return b});const turn=document.createElement('button');turn.textContent='Turn';turn.className='turn';turn.onclick=()=>{[w,h]=[h,w];fit();lay()};picks.append(turn);
const say=document.createElement('span');picks.append(say);s.prepend(picks);
const grip=document.createElement('div');grip.className='grip';grip.tabIndex=0;grip.setAttribute('role','slider');grip.setAttribute('aria-label','Width of the screen');dev.append(grip);
const room=()=>s.clientWidth-26,fit=()=>{k=Math.min(1,room()/w,Math.max(360,innerHeight*.8)/h)};
const lay=()=>{const is=name==='room'?'room':kind(Math.min(w,h)===h&&w>h&&h<560?h:w,h);dev.className='device '+is+(w>h?' across':'');f.style.width=w+'px';f.style.height=h+'px';f.style.transform=`scale(${k})`;dev.style.setProperty('--k',k);f.style.marginRight=w*(k-1)+'px';f.style.marginBottom=h*(k-1)+'px';dev.style.width=w*k+'px';dev.style.height=h*k+'px';say.textContent=`${Math.round(w)} × ${Math.round(h)} px`+(k<.995?`, shown at ${Math.round(k*100)}%`:'');turn.style.display=is==='laptop'||is==='room'?'none':'';
buttons.forEach((b,i)=>b.setAttribute('aria-pressed',list[i]===name));grip.setAttribute('aria-valuemin',280);grip.setAttribute('aria-valuemax',1280);grip.setAttribute('aria-valuenow',Math.round(w))};
const take=n=>{name=n;[,w,h]=KINDS[n];fit();s.classList.toggle('soft',!calm);lay();setTimeout(()=>s.classList.remove('soft'),260)};
const pull=to=>{name='';w=Math.max(280,Math.min(1280,room()/k,to));const near=list.find(n=>KINDS[n][1]===Math.round(w)&&KINDS[n][2]===h);if(near)name=near;lay()};
grip.addEventListener('pointerdown',e=>{dispatchEvent(new CustomEvent('scholium:knows',{detail:'screen'}));e.preventDefault();e.stopPropagation();grip.focus({preventScroll:true});grip.setPointerCapture(e.pointerId);dispatchEvent(new CustomEvent('scholium:hold',{detail:s}));const x=e.clientX,from=w;s.classList.add('sizing');const move=v=>pull(from+(v.clientX-x)/k);grip.addEventListener('pointermove',move);grip.addEventListener('lostpointercapture',()=>{grip.removeEventListener('pointermove',move);s.classList.remove('sizing')},{once:true})});
grip.addEventListener('keydown',e=>{const d={ArrowLeft:-16,ArrowRight:16,PageDown:-96,PageUp:96}[e.key];if(!d)return;e.preventDefault();e.stopPropagation();pull(w+d)});
// The page inside takes the wheel only when the pointer has come to rest on it, so that reading on is not caught in it
let last=0;addEventListener('wheel',()=>{s.classList.add('passing');clearTimeout(last);last=setTimeout(()=>s.classList.remove('passing'),350)},{passive:true});
take(list[0]);addEventListener('resize',()=>{fit();lay()})})})();
// Instructions at the point of need (R34). A hint stands where the hand or the eye already is, one at a time, in a few words. It goes
// when what it says has been done, and is not given again; nor after it has been shown three times
(()=>{let known={};try{known=JSON.parse(localStorage.getItem('scholium-knows'))||{}}catch{}const keep=()=>{try{localStorage.setItem('scholium-knows',JSON.stringify(known))}catch{}};let up=null;
const put=()=>{up?.e.remove();up=null};const knows=k=>{known[k]=9;keep();if(up?.k===k)put()};
const show=(k,at,words,left)=>{if((known[k]||0)>=3||up||!at)return;const e=document.createElement('div');e.className='hint-chip';e.setAttribute('aria-hidden','true');e.textContent=words;document.body.append(e);const r=at.right===undefined?at.getBoundingClientRect():at,W=document.documentElement.clientWidth;let w=e.offsetWidth,h=e.offsetHeight,mid=Math.max(8,Math.min(innerHeight-h-8,(Math.max(r.top,0)+Math.min(r.bottom,innerHeight))/2-h/2));
// Beside it, or else under it, or over it
if(left&&r.left<w+18&&r.left>92){e.style.whiteSpace='normal';w=Math.floor(r.left)-20;e.style.width=w+'px';h=e.offsetHeight;mid=Math.max(8,Math.min(innerHeight-h-8,(r.top+r.bottom-h)/2))}
const p=[[r.right+10,mid],[Math.min(W-w-8,Math.max(8,(r.left+r.right-w)/2)),r.bottom+8],[Math.min(W-w-8,Math.max(8,(r.left+r.right-w)/2)),r.top-h-8],[r.left-w-10,mid]].sort((a,b)=>left?(b[0]===r.left-w-10)-(a[0]===r.left-w-10):0).find(p=>p[0]>=8&&p[0]+w<=W-8&&p[1]>=8&&p[1]+h<=innerHeight-8);if(!p){e.remove();return}
e.style.left=p[0]+scrollX+'px';e.style.top=p[1]+scrollY+'px';up={k,e};known[k]=(known[k]||0)+1;keep();const my=up;setTimeout(()=>{if(up===my)put()},7000)};
addEventListener('scholium:hint',e=>show(e.detail.key,e.detail.at,e.detail.words,e.detail.left));addEventListener('scholium:knows',e=>knows(e.detail));addEventListener('scholium:letgo',put);
// A pointer that rests near something that can be pulled, or on an equation whose terms answer, is asking
const wait=(els,ms,f)=>{let t=0;for(const e of els){e.addEventListener('pointerenter',v=>{if(v.pointerType!=='mouse')return;clearTimeout(t);t=setTimeout(()=>f(e),ms)});e.addEventListener('pointerleave',()=>{clearTimeout(t)})}};
addEventListener('scholium:drawn',()=>wait(document.querySelectorAll('.sized'),900,b=>{const g=b.querySelector('.grip');if(g)show('pull',g,'pull to resize')}));
wait(document.querySelectorAll('.screen[data-on]'),900,s=>show('screen',s.querySelector('.grip'),'pull to resize'));
wait([...document.querySelectorAll('.eq')].filter(q=>q.nextElementSibling?.matches('.where')&&q.querySelector('.term')),700,q=>{if(!q.classList.contains('lit'))show('term',q.querySelector('svg')||q,'point at a term')});
wait(document.querySelectorAll('.compare.w-wipe .panes'),600,q=>show('wipe',q.querySelector('.wiper'),'slide to compare'));
document.querySelectorAll('.wiper').forEach(w=>w.addEventListener('input',()=>knows('wipe')));document.querySelectorAll('.where').forEach(w=>w.previousElementSibling?.addEventListener('pointerover',e=>{if(e.target.closest('[data-t]'))knows('term')}));
// A finger cannot rest. The first thing that can be pulled says so when it has been in view for a while
if(matchMedia('(hover:none)').matches)addEventListener('scholium:drawn',()=>{const l=document.querySelectorAll('.sized');let t=0;const o=new IntersectionObserver(v=>v.forEach(x=>{clearTimeout(t);if(x.isIntersecting)t=setTimeout(()=>{show('pull',x.target.querySelector('.grip'),'pull to resize')},1400)}),{threshold:.9});l.forEach(b=>o.observe(b))})})();

// An equation and what its terms mean: pointing at one shows the other. A touch, or the keyboard, holds it
document.querySelectorAll('.where').forEach(w=>{const eq=w.previousElementSibling;if(!eq?.matches('.eq'))return;let held=null;
const show=t=>{[eq,w].forEach(b=>{b.classList.toggle('lit',t!==null);b.querySelectorAll('[data-t]').forEach(x=>x.classList.toggle('at',x.dataset.t===t))})};
eq.querySelectorAll('.term').forEach(g=>{g.setAttribute('tabindex','0');g.setAttribute('role','button');const d=w.querySelector(`[data-t="${g.dataset.t}"]`);g.setAttribute('aria-label',d?.textContent.trim()||'');g.addEventListener('focus',()=>show(g.dataset.t));g.addEventListener('blur',()=>show(held))});
[eq,w].forEach(b=>{b.addEventListener('pointerover',e=>{if(e.pointerType==='mouse')show(e.target.closest('[data-t]')?.dataset.t??held)});b.addEventListener('pointerleave',()=>show(held));b.addEventListener('click',e=>{const t=e.target.closest('[data-t]')?.dataset.t??null;held=t===held?null:t;show(held)})});
addEventListener('scholium:letgo',()=>{held=null;show(null)});addEventListener('pointerdown',e=>{if(held!==null&&!eq.contains(e.target)&&!w.contains(e.target)){held=null;show(null)}})});
// Words that point at a part of a drawing that does not answer by itself: the part stays, and the rest fades
(()=>{let held=null;const calm=matchMedia('(prefers-reduced-motion:reduce)').matches;const drop=()=>{if(held){held.a.classList.remove('on');held.show(false);held=null}};
document.querySelectorAll('a.points[data-look]').forEach(a=>{const f=document.getElementById(decodeURIComponent(a.hash.slice(1)));if(!f||f.querySelector('.live')||!f.querySelector('[data-in]'))return;const name='|'+a.dataset.look+'|';
const show=on=>{f.classList.toggle('picked',on);f.querySelectorAll('[data-in]').forEach(m=>m.classList.toggle('in',on&&m.dataset.in.includes(name)))},off=()=>{if(held?.a!==a){show(false);if(held)held.show(true)}};
a.addEventListener('pointerenter',e=>e.pointerType==='mouse'&&show(true));a.addEventListener('pointerleave',off);a.addEventListener('focus',()=>show(true));a.addEventListener('blur',off);
a.addEventListener('click',e=>{e.preventDefault();const again=held?.a===a;drop();if(again)return;held={a,show};a.classList.add('on');show(true);const r=f.getBoundingClientRect();if(r.top<0||r.bottom>innerHeight)f.scrollIntoView({block:'center',behavior:calm?'instant':'smooth'})})});
addEventListener('scholium:letgo',drop)})();
// Pointing at things by name, and writing beside them. The author's hand is ink and the reader's is graphite.
// A lasso is a guide: it is compared with everything that has a name, and what it may mean is said in a short menu where it was
// drawn. Notes are kept as Web Annotations (W3C, 2017), whose selectors say what is meant and not where it stood.
(()=>{const D=typeof Deck==='undefined'?null:Deck,main=document.querySelector('main'),NS='http://www.w3.org/2000/svg';if(!main)return;const $$=(s,e=document)=>[...e.querySelectorAll(s)];
const el=(t,c,w)=>{const e=document.createElement(t);if(c)e.className=c;if(w!==undefined)e.textContent=w;return e};
const drawn=e=>{const r=e.getBoundingClientRect();return r.width+r.height>0&&getComputedStyle(e).visibility!=='hidden'};
const cut=(s,n=44)=>{s=s.replace(/\s+/g,' ').trim();return s.length>n?s.slice(0,s.lastIndexOf(' ',n)>20?s.lastIndexOf(' ',n):n)+' …':s};
// ---- what has a name, among what can be seen
const known=()=>{const out=[],add=(name,els,kind,range)=>{els=els.filter(drawn);if(els.length||range)out.push({name,els,kind,range})},near=e=>{const r=e.getBoundingClientRect();return r.bottom>-40&&r.top<innerHeight+40&&drawn(e)};
if(D){if(!D.quiet())for(const t of D.known())add(t.name,t.els,t.kind);return out}
for(const f of $$('main figure').filter(near)){const cap=f.querySelector('figcaption .sc')?.textContent.replace(/\.$/,'')||(f.classList.contains('photo')?'the picture':f.classList.contains('table')?'the table':'the figure');add(cap,[f.querySelector('.live')||f.querySelector('img,table')||f.querySelector('svg')||f],'figure');
const marks=$$('svg [data-name]',f).filter(drawn).filter(m=>!m.closest('.over')&&!/edge|leader|tick/.test(m.dataset.part)),own=new Map();for(const m of marks){const n=m.dataset.name,o=/ of "(.*)"$/.exec(n)?.[1];if(o!==undefined){own.has(o)||own.set(o,[]);own.get(o).push(m)}else add(cut(n.replace(/-/g,' '))+' of '+cap,[m],'mark')}for(const[o,l]of own){add(o,l,'thing');if(l.length>1)for(const m of l)add('the '+cut(m.dataset.name.replace(/"/g,'').replace(/-/g,' ')),[m],'mark')}}
for(const t of $$('main table').filter(near)){const rows=[...t.rows],heads=rows[0]?.cells[0]?.tagName==='TH'?[...rows[0].cells].map(c=>c.textContent):[];rows.forEach((r,i)=>{if(heads.length&&!i)return;const n=r.cells[0]?.textContent||'';add('row '+n,[r],'row');[...r.cells].forEach((c,j)=>j&&add(c.textContent+', '+(heads[j]||'')+' of '+n,[c],'cell'))});heads.forEach((h,j)=>add('column '+h,rows.map(r=>r.cells[j]).filter(Boolean),'column'))}
for(const q of $$('main .eq').filter(near)){add('the equation',[q.querySelector('svg')||q],'figure');const w=q.nextElementSibling;for(const g of $$('.term',q)){const d=w?.querySelector(`[data-t="${g.dataset.t}"] dt svg`);add('the term '+(d?.getAttribute('aria-label')||''),[g],'thing')}}
$$('main pre>span:not(.file)').filter(near).forEach((s,i)=>add('line '+(s.querySelector('.no')?.textContent||i+1)+': '+cut(s.textContent.replace(/^\s*\d+/,''),30),[s],'row'));
for(const p of $$('main h1,main h2,main h3,main p,main li,main dd').filter(e=>near(e)&&!e.closest('.mine,.evidence,nav,footer,.voice,.drive')))add((/^H/.test(p.tagName)?'heading ':'')+'“'+cut(p.textContent,36)+'”',[p],'text');return out};
// ---- the lasso
const inside=(poly,x,y)=>{let c=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const[a,b]=poly[i],[d,e]=poly[j];if(b>y!==e>y&&x<(d-a)*(y-b)/(e-b)+a)c=!c}return c};
const area=r=>Math.max(1,r.right-r.left)*Math.max(1,r.bottom-r.top);
const round=els=>{const r=els.map(e=>e.getBoundingClientRect());return{left:Math.min(...r.map(b=>b.left)),top:Math.min(...r.map(b=>b.top)),right:Math.max(...r.map(b=>b.right)),bottom:Math.max(...r.map(b=>b.bottom))}};
// The words in a lasso, as one stretch of text
const said=poly=>{if(D)return null;const box={l:Math.min(...poly.map(p=>p[0])),t:Math.min(...poly.map(p=>p[1])),r:Math.max(...poly.map(p=>p[0])),b:Math.max(...poly.map(p=>p[1]))};let best=null;for(const p of $$('main p,main li,main h1,main h2,main h3,main dd,main figcaption')){const q=p.getBoundingClientRect();if(q.bottom<box.t||q.top>box.b||p.closest('.mine'))continue;const w=document.createTreeWalker(p,NodeFilter.SHOW_TEXT);let first=null,last=null,n=0;for(let t;t=w.nextNode();)for(const m of t.data.matchAll(/\S+/g)){const r=document.createRange();r.setStart(t,m.index);r.setEnd(t,m.index+m[0].length);const b=r.getBoundingClientRect();if(inside(poly,(b.left+b.right)/2,(b.top+b.bottom)/2)){first=first||[t,m.index];last=[t,m.index+m[0].length];n++}}if(n&&(!best||n>best.n)){const r=document.createRange();r.setStart(...first);r.setEnd(...last);best={n,r}}}return best?.r};
const meant=poly=>{const all=known();if(poly.length<6){const[x,y]=poly[0];return all.filter(t=>t.els.some(e=>{const r=e.getBoundingClientRect(),k=t.kind==='thing'||t.kind==='mark'?5:0;return x>=r.left-k&&x<=r.right+k&&y>=r.top-k&&y<=r.bottom+k})).map(t=>({...t,score:1/area(round(t.els))})).sort((a,b)=>b.score-a.score).filter((t,i,l)=>l.findIndex(o=>o.name===t.name)===i).slice(0,5)}
const lb={left:Math.min(...poly.map(p=>p[0])),top:Math.min(...poly.map(p=>p[1])),right:Math.max(...poly.map(p=>p[0])),bottom:Math.max(...poly.map(p=>p[1]))},L=area(lb);
const held=e=>{const r=e.getBoundingClientRect();let n=0;for(let i=0;i<5;i++)for(let j=0;j<3;j++)if(inside(poly,r.left+(r.right-r.left)*(i+.5)/5,r.top+(r.bottom-r.top)*(j+.5)/3))n++;return n/15};
const like=t=>{const A=area(round(t.els)),c=t.els.reduce((s,e)=>s+held(e),0)/t.els.length;return c*(.35+.65*Math.sqrt(Math.min(A,L)/Math.max(A,L)))};
const v=all.map(t=>({...t,score:like(t)})).filter(t=>t.score>.12),r=said(poly);if(r){const b=r.getBoundingClientRect(),A=area(b),s=r.toString().trim();if(s)v.push({name:'“'+cut(s,40)+'”',els:[],range:r,kind:'words',score:.35+.65*Math.sqrt(Math.min(A,L)/Math.max(A,L))-.02})}
// A part leads to the whole that it belongs to
for(const t of v.filter(t=>t.kind==='mark')){const o=/ of "(.*)"$/.exec(t.els[0].dataset.name)?.[1],w=o!==undefined&&all.find(a=>a.kind==='thing'&&a.name===o);if(w){const h=v.find(a=>a.kind==='thing'&&a.name===o);if(h)h.score=Math.max(h.score,t.score*.97);else v.push({...w,score:t.score*.97})}}
// Several of one kind may be meant together
for(const k of['thing','row','cell','text']){const g=v.filter(t=>t.kind===k&&t.els.reduce((s,e)=>s+held(e),0)/t.els.length>.7);const line=k==='cell'&&g.length&&(g.every(t=>t.els[0].parentNode===g[0].els[0].parentNode)||g.every(t=>t.els[0].cellIndex===g[0].els[0].cellIndex));if(g.length>1&&g.length<9&&!line){const names=g.map(t=>t.name.replace(/^row /,'')),els=g.flatMap(t=>t.els);v.push({name:names.slice(0,3).join('; ')+(names.length>3?' and '+(names.length-3)+' more':''),els,parts:g,kind:'several',score:like({els})+.06})}}
return v.sort((a,b)=>b.score-a.score).filter((t,i,l)=>l.findIndex(o=>o.name===t.name)===i).filter((t,i,l)=>t.score>l[0].score*.7).slice(0,5)};
let sheet=null,poly=null,which=null,armed=false,keyed=false;
const show=t=>{$$('.meant').forEach(e=>e.classList.remove('meant'));t?.els.forEach(e=>e.classList.add('meant'));if(window.Highlight){CSS.highlights.delete('meant');if(t?.range)CSS.highlights.set('meant',new Highlight(t.range))}};
const close=()=>{which?.remove();which=null;sheet?.remove();sheet=null;poly=null;show(null);arm(false)};
const arm=on=>{armed=on;document.documentElement.classList.toggle('lassoing',on)};
const take=t=>{const s=target(t);close();dispatchEvent(new CustomEvent('scholium:meant',{detail:{name:t.name,target:s}}));write({name:t.name,target:s})};
const ask=(l,x,y)=>{which=el('div','which');which.setAttribute('role','menu');which.setAttribute('aria-label','What do you mean?');if(!l.length)which.append(el('p','','Nothing here has a name.'));l.forEach((t,i)=>{const b=el('button');b.setAttribute('role','menuitem');b.append(el('kbd','',i+1),el('span','',t.name));b.onclick=()=>take(t);b.onpointerenter=b.onfocus=()=>show(t);which.append(b)});document.body.append(which);const w=which.offsetWidth,h=which.offsetHeight;which.style.left=Math.max(8,Math.min(innerWidth-w-8,x+14))+'px';which.style.top=Math.max(8,Math.min(innerHeight-h-8,y+10))+'px';which.querySelector('button')?.focus({preventScroll:true})};
// The line is penciled in from a small circle, planted where the hand went down. Coming back to the circle fills it: let go there,
// and the outline is closed. The points are joined by curves through their middles, as a hand would
const outline=(p,shut)=>{let d='M'+p[0][0]+' '+p[0][1];for(let i=1;i<p.length-1;i++)d+='Q'+p[i][0]+' '+p[i][1]+' '+(p[i][0]+p[i+1][0])/2+' '+(p[i][1]+p[i+1][1])/2;if(p.length>1)d+='L'+p.at(-1)[0]+' '+p.at(-1)[1];return shut?d+'Z':d};
const pencil=p=>{if(!sheet){sheet=document.createElementNS(NS,'svg');sheet.setAttribute('class','lasso');const c=document.createElementNS(NS,'circle');c.setAttribute('cx',p[0][0]);c.setAttribute('cy',p[0][1]);c.setAttribute('r',6);sheet.append(document.createElementNS(NS,'path'),c);document.body.append(sheet)}
sheet.firstChild.setAttribute('d',outline(p));const e=p.at(-1);sheet.classList.toggle('home',p.length>8&&Math.hypot(e[0]-p[0][0],e[1]-p[0][1])<15)};
// Only a key that is held, or the button in the menu, makes a press a lasso. A press by itself never is one
const plant=p=>{getSelection().removeAllRanges();dispatchEvent(new Event('scholium:lasso'));poly=p;arm(true);pencil(poly)};
const down=e=>{if(keyed==='Alt'&&!e.altKey){keyed='';arm(false)}if(!armed||e.button||e.target.closest('#menu,#crystal,.which,.mine'))return;e.preventDefault();e.stopPropagation();plant([[e.clientX,e.clientY]])};
const move=e=>{if(!poly||which)return;e.preventDefault();e.stopPropagation();getSelection().removeAllRanges();const l=poly.at(-1);if(Math.hypot(e.clientX-l[0],e.clientY-l[1])<4)return;poly.push([e.clientX,e.clientY]);pencil(poly)};
const up=e=>{if(!poly||which)return;e.preventDefault();e.stopPropagation();sheet.classList.add('closed');sheet.firstChild.setAttribute('d',outline(poly,true));const no=c=>{c.preventDefault();c.stopPropagation()};addEventListener('click',no,true);setTimeout(()=>removeEventListener('click',no,true));const l=meant(poly);if(!keyed)arm(false);if(poly.length>=6)dispatchEvent(new CustomEvent('scholium:knows',{detail:'lasso'}));
// One that stands well above the others is taken; otherwise it asks
if(l.length&&poly.length>=6&&(l.length===1||l[1].score<l[0].score*.8)){take(l[0]);return}ask(l,e.clientX,e.clientY)};
addEventListener('pointercancel',()=>{if(poly&&!which)close()},true);addEventListener('dragstart',e=>{if(poly)e.preventDefault()},true);
for(const[t,f]of[['pointerdown',down],['pointermove',move],['pointerup',up]])addEventListener(t,f,{capture:true,passive:false});
addEventListener('click',e=>{if(armed&&!e.target.closest('#menu,#crystal,.which,.mine')){e.preventDefault();e.stopPropagation()}},true);
addEventListener('pointerdown',e=>{if(which&&!e.target.closest?.('.which'))close()});
const typing=e=>e.target.closest?.('input,textarea,[contenteditable]');
addEventListener('keydown',e=>{if(typing(e))return;if(which){if(/^[1-5]$/.test(e.key)){e.preventDefault();$$('button',which)[+e.key-1]?.click()}else if(e.key==='Escape')close();else if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();const b=$$('button',which);b[(b.indexOf(document.activeElement)+(e.key==='ArrowDown'?1:b.length-1))%b.length]?.focus()}return}
if((e.key==='l'||e.key==='L'||e.key==='Alt')&&!e.repeat&&!e.ctrlKey&&!e.metaKey){if(e.key==='Alt')e.preventDefault();keyed=e.key;arm(true)}
else if((e.key==='n'||e.key==='N')&&!e.ctrlKey&&!e.metaKey&&!e.altKey){const s=getSelection();if(!s.isCollapsed&&main.contains(s.anchorNode)){e.preventDefault();const r=s.getRangeAt(0).cloneRange(),a=r.startContainer,b=r.endContainer;if(a.nodeType===3){let k=r.startOffset;while(k>0&&/\S/.test(a.data[k-1]))k--;r.setStart(a,k)}if(b.nodeType===3){let k=r.endOffset;while(k>0&&k<b.length&&/\S/.test(b.data[k])&&/\S/.test(b.data[k-1]))k++;r.setEnd(b,k)}s.removeAllRanges();take({name:'“'+cut(r.toString(),40)+'”',els:[],range:r})}}else if(e.key==='Escape'&&armed)close()});
addEventListener('keyup',e=>{if(e.key==='l'||e.key==='L'||e.key==='Alt'){keyed='';if(!poly)arm(false)}});addEventListener('blur',()=>{keyed='';if(!poly)arm(false)});
// ---- what is meant, as selectors
const step=e=>{const p=e.parentNode;if(!(p instanceof Element)||e===main)return'main';if(e.id&&!e.id.startsWith('see-'))return'#'+CSS.escape(e.id);const n=[...p.children].filter(c=>c.tagName===e.tagName&&!c.classList.contains('mine')).indexOf(e)+1;return step(p)+'>'+e.tagName.toLowerCase()+`:nth-of-type(${n})`};
const css=e=>{if(D)return D.css(e);const f=e.closest('figure[id],.eq[id]');if(e.dataset.name&&f)return`#${CSS.escape(f.id)} [data-name="${CSS.escape(e.dataset.name)}"]`;if(e.classList.contains('term')&&f)return`#${CSS.escape(f.id)} .term[data-t="${e.dataset.t}"]`;if(f&&(e.matches('.live,svg,img')))return'#'+CSS.escape(f.id);return step(e)};
const quote=r=>{const all=main.cloneNode?text():'',a=before(r.startContainer,r.startOffset),x=even(r.toString());return{type:'TextQuoteSelector',exact:x,prefix:all.slice(Math.max(0,a-32),a),suffix:all.slice(a+x.length,a+x.length+32)}};
const nodes=()=>{const w=document.createTreeWalker(main,NodeFilter.SHOW_TEXT,{acceptNode:n=>n.parentElement.closest('.mine,#track,#lines,.hint,.behind,.voice,.live,svg,nav,.drive')?2:1}),o=[];for(let n;n=w.nextNode();)o.push(n);return o};
// A space is a space, whether or not a line may end there
const even=s=>s.replace(/[\u00a0\u202f\n\t]/g,' ');const text=()=>even(nodes().map(n=>n.data).join(''));const before=(c,o)=>{let k=0;for(const n of nodes()){if(n===c)return k+o;k+=n.length}return k};
const target=t=>{const source=location.href.split('#')[0],one=t=>t.range?{source,selector:quote(t.range)}:t.els.length>1&&t.kind==='thing'&&t.els[0].dataset.name?{source,selector:{type:'CssSelector',value:css(t.els[0]).replace(/\[data-name=.*$/,`[data-name$=" of \\"${CSS.escape(/ of "(.*)"$/.exec(t.els[0].dataset.name)[1])}\\""]`)}}:t.els.length>1?t.els.map(e=>({source,selector:{type:'CssSelector',value:css(e)}})):{source,selector:t.els[0].id&&t.els[0].matches('h1,h2,h3')?{type:'FragmentSelector',value:t.els[0].id,conformsTo:'http://tools.ietf.org/rfc/rfc3236'}:{type:'CssSelector',value:css(t.els[0])}};return t.parts?t.parts.flatMap(one):one(t)};
const find=a=>{const els=[],ranges=[];for(const t of[a.target].flat()){for(const s of[t.selector].flat()){if(!s)continue;if(s.type==='CssSelector'||s.type==='FragmentSelector'){let l=[];try{l=$$(s.type==='CssSelector'?s.value:'#'+CSS.escape(s.value))}catch{}l=l.filter(drawn);if(l.length)els.push(...l)}
else if(s.type==='TextQuoteSelector'){const all=text(),want=even(s.exact||'');let best=-1,most=-1;for(let i=want?all.indexOf(want):-1;i>=0;i=all.indexOf(want,i+1)){let k=0;const p=even(s.prefix||''),q=even(s.suffix||'');while(k<p.length&&all[i-1-k]===p[p.length-1-k])k++;let m=0;while(m<q.length&&all[i+s.exact.length+m]===q[m])m++;if(k+m>most){most=k+m;best=i}}
if(best>=0){const r=document.createRange();let k=0,open=false;for(const n of nodes()){if(!open&&best<k+n.length){r.setStart(n,best-k);open=true}if(open&&best+s.exact.length<=k+n.length){r.setEnd(n,best+s.exact.length-k);break}k+=n.length}ranges.push(r)}}}}return{els,ranges}};
// ---- the notes
const KEY='scholium-notes:'+(document.querySelector('link[rel=canonical]')?.href||location.pathname);let notes=[];try{notes=JSON.parse(localStorage.getItem(KEY))||[]}catch{}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(notes))}catch{}count()};
const stamp=()=>new Date().toISOString().replace(/\.\d+Z$/,'Z');
// Whose a note is: graphite is the reader's own, a color is another person's, and a dash is a program's, which has no hand
const who=a=>{const c=[a.creator].flat()[0];if(!c)return{k:'you',n:''};const n=c.name||c.nickname||(typeof c==='string'?c.replace(/^.*[\/:]/,''):'someone');if(c.type==='Software')return{k:'agent',n};let h=0;for(const x of n)h=(h*31+x.charCodeAt(0))>>>0;return{k:'p'+h%4,n}};
const WHO=['you','agent','p0','p1','p2','p3'];
const write=({name,target})=>{const a={'@context':'http://www.w3.org/ns/anno.jsonld',id:'urn:uuid:'+(crypto.randomUUID?.()||[...Array(32)].map(()=>'0123456789abcdef'[Math.random()*16|0]).join('')),type:'Annotation',motivation:'commenting',created:stamp(),body:{type:'TextualBody',value:'',format:'text/plain'},target,'scholium:name':name};notes.push(a);shown=new Set([a.id]);lay();const f=[...$$('.mine')].find(n=>n.dataset.note===a.id);f?.querySelector('textarea').focus({preventScroll:true})};
const line=(a,on)=>{const w=find(a);$$('.lit-note').forEach(e=>e.classList.remove('lit-note'));if(on)w.els.forEach(e=>e.classList.add('lit-note'))};
// Taking a note off the page takes the hand off it too, and that is not the end of writing
// All that is written beside the text has its place in one track, a column in the gutter: a small mark on the line that it is about, whose
// shape says whose hand it is from. It is opened there. Several on one line have one mark, with their number
let shown=new Set(),placed=[];const track=el('div');track.id='track';const open=ids=>{const p=placed.find(p=>ids.includes(p.a.id))||placed.find(p=>shown.has(p.a.id)),e=p&&(p.w.els[0]||p.w.ranges[0]?.startContainer.parentElement);if(e)dispatchEvent(new CustomEvent('scholium:hold',{detail:e}));shown=new Set(ids);lay()};
const heightOf=w=>{const r=w.ranges[0]?[...w.ranges[0].getClientRects()].find(b=>b.width>0):w.els[0]?.getBoundingClientRect();return r?w.ranges[0]||r.height<60?(r.top+r.bottom)/2:r.top+14:null};
const rail=()=>{const m=D?{top:0}:main.getBoundingClientRect(),pad=D?38:parseFloat(getComputedStyle(main).paddingRight),rows=[];for(const p of placed){const y=heightOf(p.w);if(y===null)continue;const l=rows.find(r=>Math.abs(r.y-y)<13);if(l)l.of.push(p);else rows.push({y,of:[p]})}rows.sort((a,b)=>a.y-b.y);
rows.forEach((r,i)=>{if(i&&r.y-rows[i-1].y<21)r.y=rows[i-1].y+21});
const old=document.activeElement?.closest?.('#track button')?.dataset.of;track.style.right=pad+'px';track.replaceChildren(...rows.map(r=>{const one=r.of.length===1,by=who(r.of[0].a),b=el('button',one?'by-'+by.k:'by-many',one?(by.n?by.n.trim()[0].toUpperCase():''):String(r.of.length)),ids=r.of.map(p=>p.a.id),on=ids.every(i=>shown.has(i));b.style.top=r.y-m.top+'px';b.dataset.of=ids.join(' ');b.setAttribute('aria-expanded',on);b.setAttribute('aria-label',r.of.map(p=>(who(p.a).n||'You')+' on '+(p.a['scholium:name']||'this')).join('; '));
b.onclick=()=>open(on?[]:ids);b.onpointerenter=b.onfocus=()=>r.of.forEach(p=>p.w.els.forEach(e=>e.classList.add('lit-note')));b.onpointerleave=b.onblur=()=>$$('.lit-note').forEach(e=>e.classList.remove('lit-note'));return b}));if(old)$$('button',track).find(b=>b.dataset.of===old)?.focus({preventScroll:true});if(rows.length){if(!track.isConnected)(D?document.body:main).append(track)}else track.remove()};
let turn=0;const again=()=>{cancelAnimationFrame(turn);turn=requestAnimationFrame(rail)};new ResizeObserver(again).observe(main);document.fonts?.ready.then(again);
addEventListener('scholium:letgo',()=>{if(shown.size&&!document.activeElement?.closest?.('.mine'))open([])});
let laying=false;const lay=()=>{const hold=document.activeElement?.closest?.('.mine')?.dataset.note;laying=true;$$('.mine').forEach(n=>n.remove());laying=false;$$('.noted-by').forEach(e=>e.classList.remove('noted-by',...WHO.map(w=>'by-'+w)));const ranges={},lost=[];
placed=notes.map(a=>({a,w:find(a)}));const spot=p=>{const n=p.w.els[0]||p.w.ranges[0];return n?n.getBoundingClientRect().top+scrollY:1e9};
for(const{a,w}of placed.sort((x,y)=>spot(x)-spot(y))){const at=w.els[0]||w.ranges[0]?.startContainer.parentElement;if(!at){if(!D||!D.holds(a))lost.push(a);continue}const by=who(a);w.els.forEach(e=>e.classList.add('noted-by','by-'+by.k));(ranges[by.k]=ranges[by.k]||[]).push(...w.ranges);if(!shown.has(a.id))continue;
const n=el('aside','note mine by-'+by.k);n.dataset.note=a.id;const t=el('textarea');t.value=a.body.value;t.rows=1;t.placeholder='Your note';t.readOnly=!!by.n;t.setAttribute('aria-label',(by.n?by.n+'’s':'Your')+' note on '+(a['scholium:name']||'this'));const fit=()=>{t.style.height='auto';t.style.height=t.scrollHeight+'px'};
t.oninput=()=>{a.body.value=t.value;a.modified=stamp();fit();keep()};t.onblur=()=>{if(!laying&&!t.value.trim()){notes=notes.filter(x=>x!==a);keep();lay()}};t.onkeydown=e=>{if(e.key==='Escape')t.blur();e.stopPropagation()};
const h=el('div','about'),x=el('button','','Remove');x.onpointerdown=e=>e.preventDefault();x.onclick=()=>{notes=notes.filter(o=>o!==a);keep();lay()};{const s=el('span');if(by.n)s.append(el('b','',by.n),' on ');s.append(a['scholium:name']||(w.ranges[0]?'“'+cut(w.ranges[0].toString(),26)+'”':'this'));h.append(s,x)}n.append(h,t);n.onpointerenter=()=>line(a,true);n.onpointerleave=()=>line(a,false);
if(D){D.card(n,at);fit();D.card(n,at);continue}let block=at;while(block.parentElement&&block.parentElement!==main&&!block.parentElement.matches('.noted>div:last-child,section'))block=block.parentElement;if(block.matches('.wide,.story,header,footer')){n.classList.add('under');block.after(n)}else block.before(n);fit()}
if(window.Highlight)for(const w of WHO){CSS.highlights.delete('noted-'+w);if(ranges[w]?.length)CSS.highlights.set('noted-'+w,new Highlight(...ranges[w]))}
if(lost.length){const n=el('section','lost mine');n.append(el('p','','Notes that have lost their place, since what they were about has changed:'));lost.forEach(a=>{const p=el('p');p.append(el('b','',a['scholium:name']||''),' '+a.body.value);n.append(p)});if(!D)main.append(n)}rail();count();if(hold)$$('.mine').find(n=>n.dataset.note===hold)?.querySelector('textarea').focus({preventScroll:true})};
// ---- their place in the menu
const box=document.querySelector('#notes');const count=()=>{if(!box)return;box.querySelector('b').textContent=notes.length?notes.length+(notes.length===1?' note':' notes'):'';box.querySelectorAll('[data-has]').forEach(b=>b.hidden=!notes.length)};
if(box){const[make,every,save,load]=box.querySelectorAll('button'),file=box.querySelector('input');make.onclick=()=>{document.querySelector('#crystal').click();arm(true)};
save.onclick=()=>{const a=el('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({'@context':['http://www.w3.org/ns/anno.jsonld',{scholium:'urn:scholium:'}],type:'AnnotationCollection',label:document.title,total:notes.length,first:{type:'AnnotationPage',items:notes}},null,1)],{type:'application/ld+json'}));a.download=(document.title||'notes').replace(/[^\p{L}\p{N} ._-]/gu,'')+' notes.jsonld';a.click()};
load.onclick=()=>file.click();every.onclick=()=>open(notes.map(n=>n.id));file.onchange=async()=>{try{const j=JSON.parse(await file.files[0].text()),l=[j.first?.items||j.items||j].flat().filter(a=>a.type==='Annotation'&&a.target&&typeof(a.body?.value??a.body?.[0]?.value)==='string').map(a=>({...a,id:String(a.id||'urn:uuid:'+Math.random()),body:Array.isArray(a.body)?a.body[0]:a.body}));notes=[...notes.filter(n=>!l.some(a=>a.id===n.id)),...l];keep();lay()}catch{}file.value=''}}
// Plots are drawn again when the page changes size, and notes hold on to what is drawn
let wait=0,wide=innerWidth;addEventListener('resize',()=>{if(innerWidth===wide)return;wide=innerWidth;clearTimeout(wait);wait=setTimeout(lay,260)});addEventListener('scholium:drawn',()=>lay());lay()})();
// Lines have numbers when they are asked for, so that a place can be said aloud. A number belongs to this width of this page. What is
// said is turned at once into the words that stand there, and those hold
const Lines=(()=>{const main=document.querySelector('main'),root=document.documentElement;if(!main)return{};let on=false,lines=[],typed='',late=0,chip=null;const box=document.createElement('div');box.id='lines';box.setAttribute('aria-hidden','true');
const LEAF='p,h1,h2,h3,li,dd,dt,tr,figcaption,.eq,pre>span,figure>div:not(.behind):not(.noted)';
const seen=e=>{const r=e.getBoundingClientRect();return r.width>0&&r.height>0};
const read=()=>{const out=[];for(const e of main.querySelectorAll(LEAF)){if(e.closest('nav,header,footer,.mine,.evidence,.behind,.voice,.drive,#track,#lines,.device,.chip .tale,.picks')||!seen(e)||getComputedStyle(e).visibility==='hidden')continue;
// A figure has one number, and so have a row, a formula and a line of code
if(e.matches('figure>div')){if(!e.querySelector('table,pre')&&e.querySelector('svg'))out.push({y:e.getBoundingClientRect().top+9,e});continue}
if(e.closest('figure>div:not(.frame)')&&e.closest('svg'))continue;if(e.matches('tr,.eq,pre>span')){const r=e.getBoundingClientRect();out.push({y:e.matches('tr')?r.top+Math.min(r.height/2,17):(r.top+r.bottom)/2,e,words:!e.matches('.eq'),whole:true});continue}
const r=document.createRange();r.selectNodeContents(e);const inner=[...e.children].find(c=>c.matches('p,ul,ol,table,pre,div'));if(inner)r.setEndBefore(inner);let last=null;for(const b of r.getClientRects()){if(b.width<1||b.height<5)continue;const m=(b.top+b.bottom)/2;if(last&&Math.abs(m-last.y)<Math.max(9,last.h*.45)){if(b.height>last.h)last.h=b.height;last.l=Math.min(last.l,b.left);last.r=Math.max(last.r,b.right);continue}if(last&&m<last.y)continue;last={y:m,h:b.height,l:b.left,r:b.right,e,words:true};out.push(last)}}
return out.sort((a,b)=>a.y-b.y).filter((l,i,v)=>!i||l.y-v[i-1].y>6)};
const set=()=>{if(!on)return;const m=main.getBoundingClientRect(),left=parseFloat(getComputedStyle(main).paddingLeft);lines=read();box.style.width=left+'px';box.replaceChildren(...lines.map((l,i)=>{const s=document.createElement('span');s.textContent=i+1;s.style.top=l.y-m.top+'px';l.y+=scrollY;return s}));if(!box.isConnected)main.append(box)};
let due=0;const later=()=>{cancelAnimationFrame(due);due=requestAnimationFrame(set)};new ResizeObserver(()=>on&&later()).observe(main);document.fonts?.ready.then(()=>on&&later());
const button=document.querySelector('#numbered');const show=v=>{on=v;root.classList.toggle('numbered',on);button?.setAttribute('aria-checked',on);try{localStorage.setItem('scholium-lines',on?'1':'')}catch{}if(on)set();else{box.remove();lines=[]}};
// The words on a line, from its first letter to its last
const stretch=l=>{if(l.whole){const r=document.createRange(),c=[...l.e.childNodes].filter(n=>!n.classList?.contains('no'));if(!c.length||!l.e.textContent.trim())return null;r.setStartBefore(c[0]);r.setEndAfter(c.at(-1));return r}const w=document.createTreeWalker(l.e,NodeFilter.SHOW_TEXT),y=l.y-scrollY,at=[];for(let t;t=w.nextNode();){for(const m of t.data.matchAll(/\S+/g)){const r=document.createRange();r.setStart(t,m.index);r.setEnd(t,m.index+m[0].length);const b=[...r.getClientRects()].find(b=>Math.abs((b.top+b.bottom)/2-y)<Math.max(9,l.h*.45));if(b)at.push([t,m.index,m.index+m[0].length])}}if(!at.length)return null;const r=document.createRange();r.setStart(at[0][0],at[0][1]);r.setEnd(at.at(-1)[0],at.at(-1)[2]);return r};
const go=(a,b=a)=>{if(!on)show(true);const A=lines[a-1],B=lines[Math.min(b,lines.length)-1];if(!A||!B)return false;dispatchEvent(new CustomEvent('scholium:knows',{detail:'number'}));const y=A.y;scrollTo({top:Math.max(0,y-innerHeight*.4),behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'});
[...box.children].forEach((s,i)=>s.classList.toggle('at',i>=a-1&&i<b));let r=null;if(A.words&&B.words){r=stretch(A);const q=stretch(B);if(r&&q)r.setEnd(q.endContainer,q.endOffset)}const s=getSelection();s.removeAllRanges();if(r)s.addRange(r);dispatchEvent(new CustomEvent('scholium:line',{detail:{from:a,to:b,range:r,elements:r?[]:[A.e]}}));return true};
// What is said, by a voice or by anything else that speaks for the reader: “line 42”, “lines 12 to 14”, “show line numbers”
const say=t=>{t=t.toLowerCase().replace(/[.,!?]/g,'').trim();const m=/^(?:go to |show me |look at )?lines? (\d+)(?: ?(?:to|through|-|–) ?(\d+))?$/.exec(t);if(m)return go(+m[1],m[2]?+m[2]:+m[1]);if(/^(show |turn on )?line numbers( on)?$/.test(t)){show(true);return true}if(/^(hide|no|turn off) line numbers$|^line numbers off$/.test(t)){show(false);return true}return false};
addEventListener('scholium:say',e=>say(String(e.detail)));
const typing=()=>{chip?.remove();chip=null;if(!typed)return;chip=document.createElement('div');chip.className='hint-chip going';chip.textContent='line '+typed;document.body.append(chip);chip.style.position='fixed';const l=main.getBoundingClientRect().left;chip.style.left=Math.max(8,l)+'px';chip.style.top='40vh'};
const done=()=>{clearTimeout(late);const n=typed;typed='';typing();if(n)go(...n.split('–').map(Number))};
button?.addEventListener('click',()=>show(!on));
addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest?.('input,textarea')||document.querySelector('.which'))return;if(e.key==='#'){e.preventDefault();show(!on);if(on&&matchMedia('(hover:hover)').matches)dispatchEvent(new CustomEvent('scholium:hint',{detail:{key:'number',at:[...box.children].find(s=>s.getBoundingClientRect().top>innerHeight*.3),words:'type a number to go there',left:true}}));return}
if(!on)return;if(/^\d$/.test(e.key)&&!(e.key==='0'&&!typed)){e.preventDefault();typed+=e.key;typing();clearTimeout(late);late=setTimeout(done,1100)}else if(e.key==='-'&&typed&&!typed.includes('–')){typed+='–';typing();clearTimeout(late);late=setTimeout(done,1600)}else if(typed&&e.key==='Enter'){e.preventDefault();done()}else if(typed&&e.key==='Backspace'){e.preventDefault();typed=typed.slice(0,-1);typing()}else if(typed&&e.key==='Escape'){typed='';typing()}});
addEventListener('scholium:letgo',()=>box.querySelectorAll('.at').forEach(s=>s.classList.remove('at')));
addEventListener('scholium:drawn',later);try{if(localStorage.getItem('scholium-lines'))show(true)}catch{}
return{show,go,say,at:()=>lines.length}})();

// The crystal: everything that governs how the page is shown has its place in one menu
(()=>{const $=s=>document.querySelector(s),$$=(s,e=document)=>[...e.querySelectorAll(s)],root=document.documentElement,gem=$('#crystal'),menu=$('#menu');
const links=$$('#list a'),heads=links.map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1))));
const here=()=>{let k=-1;heads.forEach((h,i)=>{if(h&&h.getBoundingClientRect().top<innerHeight*.4)k=i});return k};
const open=on=>{menu.hidden=!on;gem.setAttribute('aria-expanded',on);if(on){const k=here();links.forEach((a,i)=>i===k?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current'));if(k>=0){const l=$('#list');l.scrollTop=links[k].offsetTop-l.offsetTop-l.clientHeight/2}gem.classList.remove('away')}};
// What is pinned is let go by a press anywhere else, and by Escape, which also puts away whatever is on a plane above the page
const letgo=but=>dispatchEvent(new CustomEvent('scholium:letgo',{detail:but}));
addEventListener('pointerdown',e=>{const t=e.target;if(t.closest?.('a.points,.eq,.where,table[data-table],#menu,#crystal,.which,.mine,.drive,#track'))return;letgo(t.closest?.('.live')||null)});
addEventListener('keydown',e=>{if(e.key!=='Escape'||e.target.closest?.('textarea'))return;letgo(null);if(scrollY>80)document.querySelector('header.site:not(.fronted)')?.classList.add('away')});
gem.onclick=()=>open(menu.hidden);menu.addEventListener('click',e=>{if(e.target.closest('a'))open(false)});
addEventListener('pointerdown',e=>{if(!menu.hidden&&!e.target.closest('#menu,#crystal'))open(false)});
addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest('input,textarea'))return;if(e.key==='?'){e.preventDefault();open(menu.hidden);if(!menu.hidden)$('#menu button:not([hidden])')?.focus({preventScroll:true})}else if(e.key==='Escape'&&!menu.hidden){open(false);gem.focus({preventScroll:true})}});
const kept={get(k){try{return localStorage.getItem('scholium-'+k)}catch{return null}},set(k,v){try{localStorage.setItem('scholium-'+k,v)}catch{}}};
const choice=(k,use)=>{const all=$$(`[data-${k}]`,menu),to=v=>{const b=all.find(b=>b.dataset[k]===v)||all.find(b=>b.hasAttribute('data-first'));all.forEach(x=>x.setAttribute('aria-checked',x===b));use(b.dataset[k])};all.forEach(b=>b.onclick=()=>{to(b.dataset[k]);kept.set(k,b.dataset[k])});to(kept.get(k))};
choice('mode',v=>v==='auto'?delete root.dataset.mode:root.dataset.mode=v);choice('size',v=>{root.style.fontSize=v==='100'?'':v+'%';root.style.setProperty('--grown',v/100)});
Forms.fill($('#as'),()=>{const k=here();return k<0?'':heads[k].id});
if(Forms.at)document.getElementById(Forms.at)?.scrollIntoView({behavior:'instant'});
// Where the crystal would stand on the text, it leaves while the reader goes on, and comes back on the way back
let y=scrollY;addEventListener('scroll',()=>{const d=scrollY-y;if(Math.abs(d)<8)return;y=scrollY;gem.classList.toggle('away',d>0&&y>60&&menu.hidden&&y+innerHeight<root.scrollHeight-8)},{passive:true})})();
// Talking to a document. What is typed and what is said are the same words, and the names that may be said are the names in the
// document: headings, figures, curves, rows. A thing that could be two is asked about. Nothing here changes the document.
(()=>{const D=typeof Deck==='undefined'?null:Deck,$=s=>document.querySelector(s),$$=(s,e=document)=>[...e.querySelectorAll(s)],talk=$('#talk'),menu=$('#menu'),gem=$('#crystal');if(!talk)return;
const el=(t,c,w)=>{const e=document.createElement(t);if(c)e.className=c;if(w!==undefined)e.textContent=w;return e};
const ONE='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' '),TEN='twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
// Words as they are compared: small letters, no signs, and numbers in figures
const even=s=>{const w=s.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f’']/g,'').replace(/[^a-z0-9.%]+/g,' ').replace(/\.(?!\d)/g,' ').trim().split(/\s+/),o=[];for(let i=0;i<w.length;i++){const t=TEN.indexOf(w[i]),u=ONE.indexOf(w[i]);if(t>=0){const n=ONE.indexOf(w[i+1]);if(n>0&&n<10){o.push(String(20+10*t+n));i++}else o.push(String(20+10*t))}else if(u>=0)o.push(String(u));else if(w[i]==='hundred'&&/^\d$/.test(o.at(-1)||'')){let n=+o.pop()*100;if(w[i+1]==='and')i++;const a=TEN.indexOf(w[i+1]);if(a>=0){n+=20+10*a;i++}const b=ONE.indexOf(w[i+1]);if(b>0){n+=b;i++}o.push(String(n))}else o.push(w[i])}return o.filter(Boolean)};
const SMALL=new Set('the a an of to in on at and me my our for is slide section part curve line row bar please'.split(' '));
const alike=(a,b)=>{if(a===b)return 1;if(/^\d/.test(a)||/^\d/.test(b))return 0;const n=Math.min(a.length,b.length);if(n>3&&(a.startsWith(b)||b.startsWith(a)))return .9;if(n<5||Math.abs(a.length-b.length)>1)return 0;let i=0;while(a[i]===b[i]&&i<n)i++;let j=0;while(j<n-i&&a.at(-1-j)===b.at(-1-j))j++;return Math.max(a.length,b.length)-i-j<=1?.8:0};
const score=(q,name)=>{const all=even(name),n=all.filter(w=>!SMALL.has(w)),m=n.length?n:all;if(!m.length||!q.length)return 0;const got=q.reduce((s,w)=>s+Math.max(0,...m.map(x=>alike(w,x))),0);return .7*got/q.length+.3*Math.min(1,got/m.length)};
// The best of some names, or several when it is not clear which is meant
const choose=(words,names)=>{const all=even(words),q=all.filter(w=>!SMALL.has(w)),by=new Map();for(const t of names){const s=score(q.length?q:all,t.name)+(even(t.name).join(' ')===all.join(' ')?.2:0);if(s>.5&&(by.get(t.name)?.s||0)<s)by.set(t.name,{...t,s})}const l=[...by.values()].sort((a,b)=>b.s-a.s);return l.filter(t=>t.s>l[0].s-.08).slice(0,4)};
// ---- what there is to name here
const calm=()=>matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth',seen=e=>{const r=e.getBoundingClientRect();return r.height>0&&r.bottom>40&&r.top<innerHeight-40};
const bring=(e,b='start')=>e.scrollIntoView({block:b,behavior:calm()});
const heads=()=>D?D.heads().map(h=>({name:h.name,does:h.go,said:()=>'Slide '+D.no()})):$$('#list a').map(a=>{const h=document.getElementById(decodeURIComponent(a.hash.slice(1)));return{name:a.lastChild.textContent,does:()=>bring(h),said:()=>a.lastChild.textContent,n:a.firstChild.textContent.replace(/\.$/,'')}});
const figs=()=>D?D.known().filter(t=>t.kind==='figure').map(t=>({name:t.name,does:()=>{},said:()=>t.name+' is on this slide'})):$$('main figure').filter(f=>f.querySelector('figcaption .sc')).map(f=>({name:f.querySelector('.sc').textContent.replace(/\.$/,''),does:()=>bring(f,'center'),said:()=>f.querySelector('.sc').textContent.replace(/\.$/,'')}));
const things=()=>{if(D)return D.things().map(t=>({name:t.name,does:()=>D.aim(t),said:()=>t.name}));const out=[];if(!window.scholium)return out;for(const b of $$('main .live')){const near=seen(b);for(const m of $$('svg [data-name$=\'"\']',b)){const n=/ of "(.*)"$/.exec(m.dataset.name)?.[1];if(n&&!out.some(o=>o.b===b&&o.name===n))out.push({b,near,name:n,does:()=>{window.scholium.state(b,{look:n});if(!near)bring(b,'center')},said:()=>n})}}const now=out.filter(o=>o.near);return now.length?now:out};
const press=(s,said)=>()=>{const b=$(s);if(!b)return null;b.click();return said};
const section=d=>{const h=heads(),l=$$('#list a').map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1)))),k=l.findLastIndex(e=>e.getBoundingClientRect().top<innerHeight*.35),n=Math.max(0,Math.min(l.length-1,k+d));if(!h[n])return null;h[n].does();return h[n].name};
// ---- what can be said: a pattern, what it does, and what it says when it is done. Nothing done is said as null
const go=n=>{if(D){if(n<1||n>D.slides())return{no:'There are '+D.slides()+' slides'};D.jump(D.first(n));return'Slide '+n}const h=heads().find(h=>h.n===String(n));if(!h)return{no:'There is no section '+n};h.does();return h.name};
const RULES=[
[/^(?:what can i say|help|menu|open the menu)$/,()=>{if(menu.hidden)gem.click();return'The menu'}],
[/^(?:next|go on|forward|next step|continue)$/,()=>D?(D.on(),'Next'):section(1)],
[/^(?:back|go back|previous|last step)$/,()=>D?(D.back(),'Back'):section(-1)],
[/^next (?:slide|section)$/,()=>D?(D.after(),'Slide '+D.no()):section(1)],[/^(?:last|previous) (?:slide|section)$/,()=>D?(D.before(),'Slide '+D.no()):section(-1)],
[/^(?:first slide|go to the (?:start|beginning|top)|top|start)$/,()=>D?go(1):(scrollTo({top:0,behavior:calm()}),'The top')],[/^(?:go to the end|the end|end)$/,()=>D?go(D.slides()):(scrollTo({top:document.documentElement.scrollHeight,behavior:calm()}),'The end')],
[/^where were we$/,()=>D&&(D.returned()?'Slide '+D.no():{no:'The talk has not left its place'})],
[/^(?:show |show me |see )?(?:all )?(?:the |all the )?slides$/,()=>D&&(D.view('all',true),'All the slides')],
[/^(?:show |show me |open )?(?:my |the )?notes$/,()=>D?(D.view('notes',true),'Notes'):press('#notes button:nth-of-type(2):not([hidden])','Your notes')()||{no:'There are no notes yet'}],
[/^(?:full screen|fill the screen)$/,()=>D&&(D.act.full(),'Full screen')],[/^(?:blank|empty the screen|go blank)$/,()=>D&&(D.act.blank(),null)],
[/^(?:make (?:that|it|this) (?:bigger|smaller)|zoom(?: in| out)?)$/,()=>D&&(D.zoom()?'The figure':{no:'There is no figure on this slide'})],
[/^(?:show |show me |hide |see )?(?:the )?(?:data|table behind it|figure again)$/,()=>{if(D)return D.data()?'Data of the figure':{no:'There is no figure with data on this slide'};const f=$$('main figure input.see').find(i=>seen(i.closest('figure')));if(!f)return{no:'No figure with data is in view'};f.click();return f.checked?'Its data':'The figure'}],
[/^(?:let go|clear|never mind|close|cancel)$/,()=>{if(!menu.hidden)gem.click();D?D.letgo():dispatchEvent(new CustomEvent('scholium:letgo'));return'Let go'}],
[/^(?:make it )?(dark|light)(?: mode)?$/,m=>D?{no:'The ground of a slide is its author’s choice'}:press(`#menu [data-mode=${m[1]}]`,m[1]==='dark'?'Dark':'Light')()],
[/^(?:bigger|larger|smaller) (?:letters|text|type)$|^make the (?:letters|text) (?:bigger|larger|smaller)$/,(m,t)=>{if(D)return{no:'The room decides how large the letters are. Name another room, such as ballroom'};const b=$$('#menu [data-size]'),i=b.findIndex(x=>x.getAttribute('aria-checked')==='true')+(/smaller/.test(t)?-1:1);if(!b[i])return{no:/smaller/.test(t)?'They are the smallest':'They are the largest'};b[i].click();return'Letters at '+b[i].dataset.size+'%'}],
[/^(?:show (?:it |this )?as |open (?:it |this )?as )?(web page|page|paper|pdf|poster)$/,m=>{const b=$$('#as button').find(b=>new RegExp(m[1].replace('page','web'),'i').test(b.textContent));if(!b)return{no:'This document is not in that form here'};b.click();return b.textContent}],
[/^(?:show (?:it |this )?as |open (?:it |this )?as )slides$/,()=>{const b=$$('#as button').find(b=>/slides/i.test(b.textContent));if(!b)return{no:'There are no slides of it here'};b.click();return'Slides'}],
[/^(?:go to |show (?:me )?)?(?:slide |number |section |step )?(\d+)$/,m=>go(+m[1])]];
const rooms=()=>D?$$('#menu [role=radio][data-room]').map(b=>({name:b.textContent,does:()=>D.room(b.dataset.room),said:()=>'For a '+b.textContent.toLowerCase()})):[];
const obey=said=>{if(typeof Lines!=='undefined'&&Lines.say?.(said))return{done:/number/i.test(said)?'Line numbers '+(document.documentElement.classList.contains('numbered')?'on':'off'):said.trim().replace(/^./,c=>c.toUpperCase())};
const t=even(said).join(' ').replace(/^(?:please |can you |could you |scholium )+/,'').replace(/ please$/,'');if(!t)return{};
for(const[r,f]of RULES){const m=r.exec(t);if(!m)continue;const a=f(m,t);return!a?a===null?{done:''}:{no:'That can’t be done here'}:a.no?a:{done:a}}
if(/^(?:change|write|make the headline|delete|add|remove|edit)\b/.test(t))return{no:'Commands can move around and point things out, but can’t change the document'};
const m=/^(?:go to|show me|show|open|look at|highlight|where is|find|see) (.+)$/.exec(t),go2=/^(?:go to|open|find|where is)/.test(t),q=m?m[1]:t;
const names=go2?[...heads(),...figs(),...things()]:[...things(),...figs(),...heads(),...rooms()];let l=choose(q,names);if(!l.length)return{no:'Nothing here is called “'+q+'”'};
if(l.length>1)return{which:l};l[0].does();return{done:l[0].said()}};
// ---- the place to talk, in the menu
const form=el('form'),field=el('input'),mic=el('button','mic'),out=el('p','out'),keep=el('button','keep','Keep listening'),about=el('p','about');field.type='text';field.placeholder='Type or say a command';field.setAttribute('aria-label',field.placeholder);field.autocomplete='off';out.setAttribute('role','status');mic.type=keep.type='button';mic.setAttribute('aria-label','Speak');keep.setAttribute('aria-pressed','false');
mic.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0zM5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>';form.append(field);talk.append(form,out);
let chip=null,late=0;const reply=(r,said)=>{out.replaceChildren();chip?.remove();clearTimeout(late);if(r.which){out.append('Which one? ');r.which.forEach(t=>{const b=el('button','',t.name);b.type='button';b.onclick=()=>{t.does();reply({done:t.said()})};out.append(b)});if(menu.hidden){gem.click()}return}
const w=r.no||r.done;if(!w)return;out.textContent=w;out.classList.toggle('no',!!r.no);if(!menu.hidden&&!said)return;chip=el('div','reply'+(D?'':' page'),w);chip.setAttribute('aria-hidden','true');document.body.append(chip);late=setTimeout(()=>chip.remove(),4000)};
form.onsubmit=e=>{e.preventDefault();const t=field.value.trim();if(!t)return;const r=obey(t);reply(r);if(r.done!==undefined){field.value='';if(!menu.hidden&&!/^(The menu|Which)/.test(r.done))gem.click();reply(r,true)}else field.select()};field.onkeydown=e=>{if(e.key==='Escape'){field.blur();if(!menu.hidden)gem.click()}e.stopPropagation()};
addEventListener('scholium:say',e=>{if(e.detail&&e.detail.ask)e.detail.answer=obey(String(e.detail.ask))});
// ---- listening. A browser that can find the words on this device does it here; otherwise its maker's service hears them, and that is said first
const Hears=window.SpeechRecognition||window.webkitSpeechRecognition;let ear=null,way='',held=false,light=null,local=null;
const CALLED=/^(?:hey |ok |okay )?(?:s[ck]h?[oau]l\w*|sk[oau]l\w*|scol\w*)(?: (?:um|am|liam))?[ ,]*/i;
const show=on=>{mic.setAttribute('aria-pressed',on&&way!=='open');keep.setAttribute('aria-pressed',on&&way==='open');if(on&&!light){light=el('div','ear'+(D?'':' page'));light.innerHTML=mic.innerHTML;light.append(el('span','',''));light.setAttribute('aria-hidden','true');document.body.append(light)}if(!on){light?.remove();light=null}else light.lastChild.textContent=way==='open'?'say “Scholium, …”':'listening'};
const stop=()=>{way='';const e=ear;ear=null;try{e?.stop()}catch{}show(false)};
const hear=async how=>{if(!Hears){if(menu.hidden)gem.click();field.focus();return}stop();way=how;show(true);if(local===null){try{local=await Hears.available?.({langs:['en-US'],processLocally:true})==='available'}catch{local=false}if(way!==how)return}
const e=ear=new Hears();e.lang='en-US';e.continuous=how!=='once';e.interimResults=true;if(local)e.processLocally=true;
e.onresult=v=>{if(ear!==e)return;for(let i=v.resultIndex;i<v.results.length;i++){const r=v.results[i],t=r[0].transcript.trim();if(!r.isFinal){if(light&&(how!=='open'||CALLED.test(t)))light.lastChild.textContent=t.slice(-44);continue}let s=t;if(how==='open'){if(!CALLED.test(t)){show(true);continue}s=t.replace(CALLED,'')}else s=t.replace(CALLED,'')||t;const a=obey(s);if(a.no)a.no='“'+s+'”. '+a.no;if(a.done!==undefined&&!menu.hidden&&a.done!=='The menu')gem.click();reply(a,true);if(how==='once')stop();else if(light)show(true)}};
e.onerror=v=>{if(v.error==='no-speech'||v.error==='aborted')return;stop();reply({no:v.error==='not-allowed'||v.error==='service-not-allowed'?'The browser doesn’t let this page use the microphone':v.error==='network'?'The browser can’t reach its speech service':'No sound from the microphone'},true)};
e.onend=()=>{if(ear!==e)return;if(way==='open'||way==='key'&&held){try{e.start();return}catch{}}stop()};try{e.start()}catch{stop()}};
if(Hears){form.append(mic);talk.append(keep,about);mic.onclick=()=>way==='once'?stop():hear('once');keep.onclick=()=>way==='open'?stop():hear('open');
const tell=l=>about.textContent=(l?'Speech is recognized on this device.':'Your browser may send your voice to an online service to turn it into text.')+(matchMedia('(hover:none)').matches?'':' Hold T to talk at any time.');tell(false);try{Hears.available?.({langs:['en-US'],processLocally:true}).then(a=>{local=a==='available';tell(local)}).catch(()=>{})}catch{}}else{about.textContent='This browser can’t listen, but you can type the same commands. Press T to come here.';talk.append(about)}
addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.closest?.('input,textarea')||$('.which'))return;if(e.key==='t'||e.key==='T'){e.preventDefault();if(e.repeat||held)return;held=true;hear('key')}else if(e.key==='Escape'&&way==='once')stop()});
addEventListener('keyup',e=>{if((e.key==='t'||e.key==='T')&&held){held=false;if(way==='key'){const x=ear;light&&(light.lastChild.textContent='…');try{x?.stop()}catch{}setTimeout(()=>{if(ear===x)stop()},2500)}}});addEventListener('blur',()=>{held=false;if(way==='key')stop()});
})();

// Looks through every page of the site. The words are fetched when they are first asked for
(()=>{const f=document.querySelector('#find');if(!f)return;const i=f.querySelector('input'),out=f.querySelector('div'),root=document.documentElement.dataset.root||'';
let asked=null;const load=()=>asked||(asked=new Promise(r=>{const s=document.createElement('script');s.src=root+'a/find.85d89d746f.js';s.onload=r;document.head.append(s)}));
const fold=s=>s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,''),starts=(s,q)=>(' '+s).replace(/[^\p{L}\p{N}]/gu,' ').includes(' '+q);
const show=async()=>{await load();const w=fold(i.value).split(/\s+/).filter(Boolean);f.parentElement.classList.toggle('finding',w.length>0);if(!w.length){out.replaceChildren();return}const hits=[];
for(const[t,u,s]of FIND)for(const[h,id,x]of s){const T=fold(t),H=fold(h),X=fold(x);let points=0,own=!id;if(w.every(q=>{const a=starts(T,q)?(id?1:8):0,b=starts(H,q)?5:0,c=starts(X,q)?1:0;if(b||c)own=true;points+=a+b+c;return a+b+c>0})&&own)hits.push({points,t,h,to:root+u+(id?'#'+id:''),x,X})}
hits.sort((a,b)=>b.points-a.points);out.replaceChildren(...hits.slice(0,8).map(h=>{const a=document.createElement('a'),b=document.createElement('b'),s=document.createElement('small');a.href=h.to;b.textContent=h.h||h.t;const k=Math.max(0,h.X.indexOf(w[0])),from=k<50?0:h.x.indexOf(' ',k-40)+1;s.textContent=(h.h?h.t+' · ':'')+(from?'… ':'')+h.x.slice(from,from+110)+(h.x.length>from+110?' …':'');a.append(b,s);return a}));
if(!hits.length){const p=document.createElement('p');p.textContent='Nothing here has all of these words.';out.append(p)}};
i.addEventListener('input',show);i.addEventListener('keydown',e=>{if(e.key==='Enter')out.querySelector('a')?.click();if(e.key==='Escape'){if(i.value){i.value='';show();e.stopPropagation()}else document.querySelector('#crystal').click()}});
addEventListener('keydown',e=>{if(e.key!=='/'||e.ctrlKey||e.metaKey||e.altKey||e.target.closest('input,textarea'))return;e.preventDefault();if(document.querySelector('#menu').hidden)document.querySelector('#crystal').click();i.focus()})})();

// The bar goes away as the reader goes on, and comes back on the way back, at the top edge, or when the keyboard reaches it
(()=>{const bar=document.querySelector('header.site');if(!bar)return;let y=scrollY,up=0;const stays=bar.classList.contains('fronted'),set=away=>bar.classList.toggle('away',away&&!stays&&!bar.contains(document.activeElement));
addEventListener('scroll',()=>{const d=scrollY-y;y=scrollY;bar.classList.toggle('over',y>4);if(y<80){up=0;set(false);return}if(d>0){up=0;if(d>2)set(true)}else{up-=d;if(up>24)set(false)}},{passive:true});
addEventListener('pointermove',e=>{if(e.pointerType==='mouse'&&e.clientY<14)set(false)});bar.addEventListener('focusin',()=>set(false));bar.classList.toggle('over',y>4)})();

// The front of a home page. The crystal is a solid and can be turned. As the reader goes on it becomes the small crystal at the
// foot of the window, which holds the menu, and the bar takes over the name and what it stands for
(()=>{const front=document.querySelector('#front');if(!front)return;const root=document.documentElement,holder=front.querySelector('.gem'),svg=holder.querySelector('svg'),gem=document.querySelector('#crystal'),$=s=>svg.querySelector(s),still=matchMedia('(prefers-reduced-motion:reduce)');
const Q=Math.PI/2,T=[0,-13],B=[0,21],belt=a=>[13*Math.cos(a),3*Math.sin(a)],P=v=>(v[0]*10).toFixed(1)+' '+(v[1]*10).toFixed(1),to=(v,e,k)=>[v[0]+(e[0]-v[0])*k,v[1]+(e[1]-v[1])*k];
const wash=$('.wash'),faces=[...wash.children];while(faces.length<8){const f=faces[0].cloneNode();wash.append(f);faces.push(f)}
// Four sides over the belt and four under it. What faces the reader is ink and wash, what does not is graphite
const draw=yaw=>{const a=((yaw%Q)+Q)%Q;let k=0,line='',back='',level='';faces.forEach(f=>f.removeAttribute('d'));
for(let i=0;i<4;i++){const p=a+i*Q,A=belt(p),C=belt(p+Q);for(const[end,up,n]of[[T,true,9],[B,false,14]]){const s=(C[0]-A[0])*(end[1]-A[1])-(C[1]-A[1])*(end[0]-A[0]),shape=`M${P(A)}L${P(end)}L${P(C)}L${P(A)}`;
if((up?s:-s)<=.01){back+=shape;continue}line+=shape;for(let j=1;j<n;j++)level+=`M${P(to(A,end,j/n))}L${P(to(C,end,j/n))}`;
const x=Math.max(0,Math.min(1,(Math.cos(p+Q/2)/Math.SQRT1_2+1)/2)),e=x*x*(3-2*x)*100,f=faces[k++];f.setAttribute('d',shape+'Z');f.style.fill=`color-mix(in srgb,var(--mark-${up?'facet':'dark'}) ${e.toFixed(1)}%,var(--mark-${up?'light':'mid'}))`}}
$('.ink').setAttribute('d',line);$('.hidden').setAttribute('d',back);$('.levels').setAttribute('d',level);svg.classList.toggle('turned',Math.min(a,Q-a)>.02)};
let own=0,spin=0,drag=null,wait=0,last=null;const need=()=>{if(!wait)wait=requestAnimationFrame(frame)};
const frame=()=>{wait=0;const p=Math.max(0,Math.min(1,scrollY/(front.offsetHeight*.6))),e=p*p*(3-2*p);
// A quarter turn gives the same crystal, so it always comes to rest as the mark
if(!drag){if(Math.abs(spin)>.003){own+=spin;spin*=.95;need()}else{const d=Math.round(own/Q)*Q-own;if(Math.abs(d)>.001){own+=d*.1;need()}else own+=d}}
const yaw=own+(still.matches?0:e*2*Q);if(yaw!==last){last=yaw;draw(yaw)}
const title=front.querySelector('h1').getBoundingClientRect();root.classList.toggle('past',title.bottom<70);
// It goes to its place where there is a margin for it. On a narrow page it stays where it is and goes with the page
const goes=innerWidth>=992&&!still.matches;if(goes){const h=holder.getBoundingClientRect(),g=gem.getBoundingClientRect(),s=gem.firstElementChild.clientHeight*.85/(svg.clientHeight*340/460);
svg.style.transform=p?`translate(${((g.left+g.width/2-h.left-h.width/2)*(1-(1-p)**3)).toFixed(1)}px,${((g.top+g.height/2-h.top-h.height/2)*e).toFixed(1)}px) scale(${(1+(s-1)*e).toFixed(4)})`:'';svg.style.setProperty('--gone',Math.min(1,p*2.5))}else{svg.style.transform='';svg.style.setProperty('--gone',0)}
svg.style.visibility=goes&&p===1?'hidden':'';root.classList.toggle('docked',goes?p===1:holder.getBoundingClientRect().bottom<90)};
svg.addEventListener('pointerdown',e=>{if(e.button)return;drag={x:e.clientX,from:e.clientX,t:e.timeStamp};spin=0;svg.setPointerCapture(e.pointerId);svg.classList.add('held')});
svg.addEventListener('pointermove',e=>{if(!drag)return;const d=(drag.x-e.clientX)/svg.clientWidth*2.8;spin=d;own+=d;drag.x=e.clientX;drag.t=e.timeStamp;need()});
// Pressed and not turned, it is what every crystal is: the way to the menu
const drop=e=>{if(!drag)return;if(e.timeStamp-drag.t>80||still.matches)spin=0;const moved=Math.abs(drag.x-drag.from)>4;drag=null;svg.classList.remove('held');if(!moved&&e.type==='pointerup')setTimeout(()=>gem.click());need()};svg.addEventListener('pointerup',drop);svg.addEventListener('pointercancel',drop);
root.classList.add('fronted');if(scrollY<40&&!still.matches){svg.classList.add('begin');setTimeout(()=>svg.classList.remove('begin'),2600)}
addEventListener('scroll',need,{passive:true});addEventListener('resize',need);frame()})();
// On a small screen the ways through the site fold into a menu, and the bar keeps to one line
(()=>{const h=document.querySelector('header.site'),n=h?.querySelector('nav');if(!n||!n.children.length)return;const b=document.createElement('button');b.type='button';b.className='folded';n.id=n.id||'ways';b.setAttribute('aria-controls',n.id);b.innerHTML='Menu<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M1 3.5h10M1 8.5h10"/></svg>';
const set=v=>{h.classList.toggle('open',v);b.setAttribute('aria-expanded',v)};set(false);h.insertBefore(b,n);h.classList.add('folds');b.onclick=()=>set(!h.classList.contains('open'));
n.addEventListener('click',e=>{if(e.target.closest('a'))set(false)});document.addEventListener('pointerdown',e=>{if(!h.contains(e.target))set(false)});addEventListener('keydown',e=>{if(e.key==='Escape'&&h.classList.contains('open')){set(false);b.focus()}});addEventListener('scroll',()=>{if(h.classList.contains('open'))set(false)},{passive:true})})();
}

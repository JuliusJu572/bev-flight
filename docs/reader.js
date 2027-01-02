"use strict";
// Progressive navigation. Headings and all experiment links work without this script.
(()=>{
  const get=id=>document.getElementById(id);
  const bar=get("readerBar"), modal=get("topicsDialog");
  if(!bar||!modal||!modal.showModal)return;
  const article=document.querySelector("article"), menu=get("topicLinks"), field=get("topicSearch");
  const cn=document.documentElement.lang.startsWith("zh");
  const entries=[],item=get("readingTitle"), counter=get("readingNo"), done=get("readingDone");
  const compact=s=>s.replace(/\s+/g," ").toLocaleLowerCase().normalize("NFKC").trim();
  let group=0, rank=0;
  for(const h of article.querySelectorAll("section>h2, section>h3")){
    const parent=h.tagName==="H2";
    if(parent){group++; rank=0}else rank++;
    const id=parent?h.closest("section").id:h.id;
    if(!id)continue;
    const mark=String(group).padStart(2,"0");
    const number=parent?mark:mark+"."+String(rank).padStart(2,"0");
    const text=h.textContent.trim();
    const a=document.createElement("a");
    a.href="#"+id;
    a.className=parent?"readerMajor":"readerMinor";
    const num=document.createElement("span"),title=document.createElement("b");
    num.textContent=number;title.textContent=text;
    a.append(num,title);
    const excerpt=document.createElement("small");
    excerpt.hidden=true;
    a.append(excerpt);
    // Limit matching to the text in this subsection, including captions and tables.
    let n=h.nextElementSibling,words=[];
    while(n&&!/^H[23]$/.test(n.tagName)){
      if(!/^(?:SCRIPT|STYLE)$/.test(n.tagName))words.push(n.textContent);
      n=n.nextElementSibling;
    }
    const prose=words.join(" ").replace(/\s+/g," ").normalize("NFKC").trim();
    entries.push({h,a,text,id,number,excerpt,prose,body:compact(prose),heading:compact(text)});
    menu.append(a);
    a.addEventListener("click",e=>{
      if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
      modal.close();
      requestAnimationFrame(()=>document.getElementById(id).scrollIntoView({block:"start"}));
    });
  }
  if(!entries.length)return;
  let current=-1,starts=[],top=0,length=1,scheduled=false,dirty=true;
  const langLinks=document.querySelectorAll("[data-translation]");
  function point(entry){
    for(const a of langLinks){
      const url=new URL(a.dataset.translation,location.href);
      url.search=location.search;
      url.hash=entry?"#"+entry.id:location.hash;
      a.href=url.href;
    }
  }
  function update(){
    scheduled=false;
    const y=scrollY;
    if(dirty){
      dirty=false;
      starts=entries.map(e=>e.h.getBoundingClientRect().top+y-98);
      top=article.getBoundingClientRect().top+y;
      length=Math.max(1,article.offsetHeight-innerHeight);
    }
    const i=starts.findLastIndex?starts.findLastIndex(s=>s<=y):starts.reduce((a,b,i)=>b<=y?i:a,-1);
    const next=Math.max(0,i);
    if(current!==next){
      if(current!==-1)entries[current].a.removeAttribute("aria-current");
      current=next;
      const e=entries[current];
      e.a.setAttribute("aria-current","location");
      item.textContent=e.text;item.title=e.text;counter.textContent=e.number;
      point(e);
    }
    done.style.transform="scaleX("+Math.min(1,Math.max(0,(y-top)/length))+")";
  }
  function scroll(){if(!scheduled){scheduled=true;requestAnimationFrame(update)}}
  function resize(){dirty=true;scroll()}
  function filter(){
    const token=compact(field.value);
    let count=0;
    for(const e of entries){
      const j=e.body.indexOf(token),title=e.heading.includes(token);
      e.a.hidden=j===-1&&!title;
      if(!e.a.hidden)count++;
      e.excerpt.hidden=title||j===-1;
      if(!e.excerpt.hidden){
        const k=Math.max(0,j-31),end=j+token.length+48;
        e.excerpt.textContent=(k?"…":"")+e.prose.slice(k,end)+(end<e.prose.length?"…":"");
      }
    }
    get("matchTotal").textContent=count+" / "+entries.length;
    menu.scrollTop=0;
  }
  field.addEventListener("input",filter);
  get("closeReader").onclick=()=>modal.close();
  modal.addEventListener("keydown",e=>{
    if(e.key==="Escape"&&!e.isComposing){
      e.preventDefault();modal.close();
    }
  });
  get("openReader").onclick=()=>{
    field.value="";filter();modal.showModal();field.focus({preventScroll:true});
    entries[Math.max(0,current)].a.scrollIntoView({block:"center"});
  };
  modal.addEventListener("click",e=>{
    if(e.target!==modal)return;
    const b=modal.getBoundingClientRect();
    if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)modal.close();
  });
  // Keep the reading position when following the language link. The header
  // still acts as a language switch for the current demo at the top.
  for(const a of langLinks)a.addEventListener("click",()=>{
    point(scrollY>top-92?entries[current]:null);
  });
  bar.hidden=false;
  get("openReader").title=cn?"检索整篇笔记":"Search the full article";
  addEventListener("scroll",scroll,{passive:true});
  addEventListener("resize",resize);
  if(window.ResizeObserver)new ResizeObserver(resize).observe(document.querySelector("main"));
  if(document.fonts)document.fonts.ready.then(resize);
  update();
})();

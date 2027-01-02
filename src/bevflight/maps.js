// Inverse of replay_codec.pack_maps. The viewer operates on the same
// records for local exports and the column-compressed web gallery.
async function inflateDeltas(encoded){
 const text=atob(encoded),buf=new Uint8Array(text.length);
 for(let i=0;i<buf.length;i++)buf[i]=text.charCodeAt(i);
 const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate"));
 return new Uint8Array(await new Response(stream).arrayBuffer())
}
async function restoreLayers(run){
 const n=run.grid.width*run.grid.height,m=run.layers.rows;
 if(!Number.isSafeInteger(n)||n<1||n>4000000||!Number.isSafeInteger(m)||m<1||m>1000000)throw Error("Invalid log dimensions");
 const data=await inflateDeltas(run.layers.z);
 if(data.length!==8*n+116*m)throw Error("Truncated log");
 delete run.layers;
 const ground=new Float64Array(n),top=new Float64Array(n),cost=new Float64Array(n),labels=new Int16Array(n);
 const accum=new Int16Array(4),row=new Int32Array(29);
 for(let i=0;i<n;i++){
   for(let c=0;c<4;c++)accum[c]+=data[i+c*2*n]|(data[i+(c*2+1)*n]<<8);
   ground[i]=accum[0]/10;
   top[i]=(((accum[1]+accum[0])<<16)>>16)/10;
   cost[i]=accum[2]/100;
   labels[i]=accum[3]
 }
 Object.assign(run.truth,{ground:Array.from(ground),top:Array.from(top),cost:Array.from(cost),labels:Array.from(labels)});
 run.ticks=[];run.dynamics=[];
 for(let i=0;i<m;i++){
   const rec=[];
   for(let k=0;k<29;k++){
     const a=8*n+i+4*k*m;
     row[k]+=data[a]|(data[a+m]<<8)|(data[a+2*m]<<16)|(data[a+3*m]<<24);
     rec.push(row[k]===-2147483648?null:row[k]/10000)
   }
   run.ticks.push(rec.slice(0,19));run.dynamics.push(rec.slice(19))
 }
}
async function restoreMaps(run){
 if(run.layers)await restoreLayers(run);
 if(!run.map_columns)return;
 const raw=await inflateDeltas(run.map_columns);
 delete run.map_columns;
 const count=run.grid.width*run.grid.height;
 if(!Number.isSafeInteger(count)||count<1||count>4000000)throw Error("Invalid grid size");
 let start=0;
 const groups=[4,4,10,6,12].map((width,g)=>{
   const stride=run.maps.reduce((sum,f)=>sum+f.sizes[g],0);
   const offsets=Array.from({length:width},(_,i)=>start+stride*i);
   start+=stride*width;
   return offsets
 });
 if(raw.length!==start)throw Error("Truncated map stream");
 const semantic=run.map_transform===2;
 if(run.map_transform!==undefined){
   if(!semantic&&run.map_transform!==1)throw Error("Unrecognized map transform");
   for(const [group,high] of [[2,5],[2,7],[3,5]]){
     const p=groups[group],n=p[1]-p[0];
     for(let i=0;i<n;i++)raw[p[high]+i]-=raw[p[high-1]+i]>>7
   }
   const o=groups[4],n=o[1]-o[0];
   if(!semantic)for(let j=0;j<n;j++)raw[o[0]+j]-=raw[o[1]+j]+raw[o[2]+j]+raw[o[3]+j]+raw[o[4]+j]+raw[o[5]+j];
   delete run.map_transform
 }
 const cells=new Uint8Array(12*count), floors=new Int16Array(2*count),heights=new Int16Array(count);
 const kinds=new Uint8Array(count),seen=new Uint8Array(count);
 const slot=[0,4,3,2,1,0,0,0,5];
 const read=(a,k)=>raw[a[k]++];
 const word=(a,k)=>read(a,k)|(read(a,k+1)<<8);
 const idx=(a,n,fn)=>{
    let id=0;
    for(let j=0;j<n;j++){
       id+=word(a,0)|(word(a,2)<<16);
       if(id<0||id>=count)throw Error("Invalid map index");
       fn(id)
    }
 };
 const encode=a=>{
    let s="";
    for(let i=0;i<a.length;i+=8192)s+=String.fromCharCode(...a.subarray(i,i+8192));
    return btoa(s)
 };
 for(const f of run.maps){
   const [nv,nr,nu,na,n]=f.sizes,[v,r,u,a,obs]=groups;
   delete f.sizes;
   f.visible=[];f.remove=[];f.update=[];f.air=[];
   idx(v,nv,id=>f.visible.push(id));
   idx(r,nr,id=>f.remove.push(id));
   let lastFloor=0;
   idx(u,nu,id=>{
     const k=2*id,first=semantic&&!seen[id];
     floors[k]=(first?lastFloor:floors[k])+word(u,4);
     floors[k+1]=(first?floors[k]:floors[k+1])+word(u,6);
     lastFloor=floors[k];seen[id]=1;
     kinds[id]=(semantic?kinds[id]:0)+read(u,8);
     f.update.push([id,floors[k]/10,floors[k+1]/10,kinds[id],read(u,9)])
   });
   idx(a,na,id=>{heights[id]+=word(a,4);f.air.push([id,heights[id]/10])});
   const evidence=new Uint8Array(n*11),bands=new Uint8Array(n);
   let j=0;
   for(let i=0;i<nv;i+=2)for(let id=f.visible[i];id<=f.visible[i+1];id++,j++){
      if(semantic){
        const off=12*id,peak=slot[kinds[id]]||0;
        let total=read(obs,0)-1;
        for(let k=1;k<6;k++){
          const idx=off+(k===peak?0:k);
          cells[idx]+=read(obs,k);total-=cells[idx]
        }
        cells[off+peak]=total;
        const lo=read(obs,6),hi=read(obs,7)-(lo>>7);
        const mean=lo+(hi<<8)+1000+floors[2*id+1];
        cells[off+6]=mean;cells[off+7]=mean>>8;
        cells[off+8]+=read(obs,8);
        cells[off+9]=Math.min(5,(cells[off+9]+1)&255)+read(obs,9);
        cells[off+10]+=read(obs,10);cells[off+11]+=read(obs,11)
      }else for(let k=0;k<12;k++)cells[12*id+k]+=read(obs,k);
      for(let k=0;k<11;k++)evidence[11*j+k]=cells[12*id+k];
      bands[j]=cells[12*id+11]
   }
   if(j!==n)throw Error("Map cell count mismatch");
   f.evidence=encode(evidence);f.band=encode(bands)
 }
}

// Decode every .bev with the same JS as the browser. For release creation,
// compare against the pre-transcode JSON flight logs. For CI or offline use,
// the published hashes suffice. Preview RGB quality has its own audit.
import fs from 'node:fs'
import path from 'node:path'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import vm from 'node:vm'
import {parseArgs} from 'node:util'

const {values} = parseArgs({options:{
  site:{type:'string',default:'docs/demos'},
  source:{type:'string'},
  output:{type:'string',default:'reports/viewer-audit.json'},
  subset:{type:'string'},
  check:{type:'boolean',default:false}
}})
if(!values.check && !values.source) throw Error('Supply --source cache_layout.json for a new audit, or --check')
if(values.subset && !values.check && values.output==='reports/viewer-audit.json') throw Error('Use a separate output for subsets')
const project=path.dirname(path.dirname(fileURLToPath(import.meta.url)))
const text=p=>fs.readFileSync(p,'utf-8')
const read=p=>JSON.parse(text(p))
const load=p=>JSON.parse(gunzipSync(fs.readFileSync(p)).toString('utf8'))
const h=()=>createHash('sha256')
const source=text(path.join(project,'src/bevflight/maps.js'))
const restore=vm.runInThisContext('(()=>{'+source+'\nreturn restoreMaps})()')
const report={decoder:h().update(source).digest('hex'),flights:0,observations:0,control_samples:0,visible_columns:0,files:{}}
// Source trees keep secondary flights beside docs. The offline distribution
// restores every flight under demos so it can run without the remote host.
const roots=[values.site]
const store=path.join(project,'recordings')
if(path.resolve(values.site)===path.join(project,'docs','demos')&&fs.existsSync(store))roots.push(store)
const locations=new Map()
for(const root of roots){
  for(const name of fs.readdirSync(root).filter(n=>n.endsWith('.bev'))){
    assert(!locations.has(name),'duplicate recording '+name)
    locations.set(name,path.join(root,name))
  }
}
const files=[...locations.keys()].sort()
const index=values.source?read(values.source):null
const release=values.check?read(values.output):null
if(!values.subset){
  assert.equal(files.length,495,'expected all gallery, speed, paired and district recordings')
  if(index)assert.deepEqual(Object.keys(index).sort(),files)
}
for (const name of files) {
  if(values.subset&&!values.subset.split(',').includes(name.slice(0,-4)))continue
  const blob=load(locations.get(name))
  if(index)assert.equal(index[name].length,blob.runs.length)
  const hashes=[]
  for(const [j,run] of blob.runs.entries()) {
    const tag=name+'#'+j
    const expected=index?fingerprint(load(index[name][j])):release.files[name][j]
    await restore(run)
    const actual=fingerprint(run)
    assert.equal(actual,expected,'inexact signal reconstruction in '+tag)
    assert.equal(run.maps.length,run.feeds.length,tag+' cameras and observations disagree')
    hashes.push(actual)
    report.observations+=run.maps.length
    report.control_samples+=run.ticks.length
    report.flights++
    for (const m of run.maps){
      const count=m.visible.reduce((a,x,k)=>a+(k%2?x+1:-x),0)
      report.visible_columns+=count
      if(m.evidence)assert.equal(Buffer.from(m.evidence,'base64').length,count*11)
      if(m.band)assert.equal(Buffer.from(m.band,'base64').length,count)
    }
  }
  report.files[name]=hashes
  if(Object.keys(report.files).length%20===0)console.log(name,report.flights,report.visible_columns)
}
if(!Object.keys(report.files).length)throw Error('No replays selected')
if(values.check) {
  if(!values.subset)assert.deepEqual(report,release)
}else fs.writeFileSync(values.output,JSON.stringify(report,null,2)+'\n')
console.log(Object.keys(report.files).length,'files verified',JSON.stringify({...report,files:undefined}))

function fingerprint(r) {
  const sha=h()
  function push(x){sha.update(JSON.stringify(x)+'\n')}
  const {ground,top,cost,labels}=r.truth
  push([r.scene,r.grid,r.metrics,r.limits])
  push([ground,top,cost,labels])
  push([r.ticks,r.dynamics,r.events,r.search])
  for(const f of r.maps){
    push([f.time,f.new,f.bytes,f.visible,f.remove,f.update,f.air,f.evidence,f.band,f.nadir])
  }
  return sha.digest('hex')
}


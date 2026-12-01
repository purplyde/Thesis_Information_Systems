'use strict';
const $ = id => document.getElementById(id);
let config, rows = [], index = 0, dataset, dirty = false, revision = 0, pending = null, timer;
const combos = {};
async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-Annotation-Client':'local-ui'}, body:JSON.stringify(payload)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Could not save.');
  return result;
}
function error(message) { $('error-banner').textContent = message; $('error-banner').hidden = !message; }
function status(text, mode='') { $('save-status').textContent = text; $('save-status').className = 'save-status '+mode; }
class Combo {
  constructor(name, change) {
    this.name=name; this.value=''; this.options=[]; this.active=0;
    const host=$(name+'-combo');
    this.control=document.createElement('div'); this.control.className='combo-control';
    this.input=document.createElement('input'); this.input.id=name+'-input'; this.input.placeholder='Type to search…'; this.input.autocomplete='off';
    this.input.setAttribute('role','combobox'); this.input.setAttribute('aria-autocomplete','list'); this.input.setAttribute('aria-controls',name+'-options'); this.input.setAttribute('aria-expanded','false');
    const toggle=document.createElement('button'); toggle.type='button'; toggle.className='combo-toggle'; toggle.textContent='⌄'; toggle.setAttribute('aria-label','Open '+name+' choices');
    this.menu=document.createElement('div'); this.menu.className='combo-menu'; this.menu.id=name+'-options'; this.menu.setAttribute('role','listbox'); this.menu.hidden=true;
    this.control.append(this.input,toggle); host.append(this.control,this.menu);
    this.input.addEventListener('focus',()=>{this.input.select();this.open('');});
    this.input.addEventListener('input',()=>this.open(this.input.value));
    toggle.addEventListener('click',()=>{this.input.focus();this.open('');});
    this.input.addEventListener('blur',()=>this.close());
    this.input.addEventListener('keydown',e=>{
      if(e.key==='Escape'){e.preventDefault();this.close();}
      if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();if(this.menu.hidden)this.open('');else{this.active=(this.active+(e.key==='ArrowDown'?1:-1)+this.filtered.length)%Math.max(1,this.filtered.length);this.paint();}}
      if(e.key==='Enter'&&!this.menu.hidden){e.preventDefault();if(this.filtered[this.active])this.choose(this.filtered[this.active]);}
    });
    this.change=change;
  }
  setOptions(options){this.options=options;}
  caption(){return this.options.find(o=>o.value===this.value)?.label || this.value;}
  set(value){this.value=value;this.input.value=this.caption();this.close();}
  close(){this.menu.hidden=true;this.input.setAttribute('aria-expanded','false');this.input.removeAttribute('aria-activedescendant');this.input.value=this.caption();}
  open(query){const normalized=query.toLowerCase().replaceAll('_',' ');this.filtered=this.options.filter(o=>(o.label+' '+o.value).toLowerCase().replaceAll('_',' ').includes(normalized));this.active=0;this.menu.hidden=false;this.input.setAttribute('aria-expanded','true');this.paint();}
  paint(){this.menu.replaceChildren();if(!this.filtered.length){const no=document.createElement('div');no.className='no-results';no.textContent='No matching options';this.menu.append(no);return;}
    this.filtered.forEach((option,i)=>{const button=document.createElement('button');button.type='button';button.className='combo-option'+(i===this.active?' active':'');button.id=this.name+'-option-'+i;button.setAttribute('role','option');button.setAttribute('aria-selected',String(option.value===this.value));button.textContent=option.label;if(option.label!==option.value){const small=document.createElement('small');small.textContent=option.value;button.append(small);}button.addEventListener('mousedown',e=>e.preventDefault());button.addEventListener('click',()=>this.choose(option));this.menu.append(button);});
    this.input.setAttribute('aria-activedescendant',this.name+'-option-'+this.active);this.menu.children[this.active]?.scrollIntoView({block:'nearest'});
  }
  choose(option){this.value=option.value;this.close();this.change();}
}
function fields(){return {scope_status:combos.scope.value,domain_relation:combos.domain.value,nearest_intent:combos.intent.value,rationale:$('rationale').value};}
function intentOptions(){const options=config.intents.map(o=>({value:o.value,label:o.value}));if(combos.scope.value==='clearly_unsupported')options.unshift({value:'not_applicable',label:'Not applicable — no meaningful nearest intent'});combos.intent.setOptions(options);if(combos.intent.value==='not_applicable'&&!options.some(o=>o.value==='not_applicable'))combos.intent.set('');$('intent-definition').textContent=config.intents.find(o=>o.value===combos.intent.value)?.definition || (combos.intent.value==='not_applicable'?'No supported intent provides a meaningful comparison.':'Type a letter or keyword to search all 77 labels.');}
function changed(){intentOptions();dirty=true;revision++;status('Saving…','pending');clearTimeout(timer);timer=setTimeout(()=>flush().catch(()=>{}),350);}
function progress(){const complete=rows.filter(r=>r._complete).length;const drafts=rows.filter(r=>!r._complete&&r.annotated_at).length;$('progress-count').textContent=complete+' / '+rows.length;$('draft-count').textContent=drafts?' · '+drafts+' drafts':'';$('progress-fill').style.width=(rows.length?100*complete/rows.length:0)+'%';}
function displayStamp(row){$('annotated-at').textContent=row.annotated_at?new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Berlin',year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',timeZoneName:'short'}).format(new Date(row.annotated_at)):'Filled automatically on save';$('completion-state').textContent=row._complete?'Complete':row.annotated_at?'Draft':'Unannotated';$('completion-state').className='pill '+(row._complete?'complete':'draft');}
async function flush(){clearTimeout(timer);if(pending){await pending;if(dirty)return flush();return;}if(!dirty||!rows.length)return;
  const snapshot=fields(), savedRevision=revision, current=rows[index], currentIndex=index;
  pending=(async()=>{try{const result=await api('/api/save',{dataset,sample_id:current.sample_id,version:current._version,fields:snapshot});rows[currentIndex]=result.row;config.timezone_label=result.timezone_label;$('timezone').textContent=config.timezone_label;dirty=revision!==savedRevision;displayStamp(result.row);progress();error(result.warning||'');status(dirty?'Saving…':result.row._complete?'Saved · complete':'Saved · draft',dirty?'pending':'');}catch(e){dirty=true;error(e.message+' Changes are still in this page. Retry by editing or navigating; for a conflicting edit, reload the page after copying your draft.');status('Not saved','error');throw e;}})();
  try{await pending;}finally{pending=null;}if(dirty)return flush();
}
async function show(target){await flush();index=target;const row=rows[index];if(!row)return;combos.scope.set(row.scope_status);combos.domain.set(row.domain_relation);intentOptions();combos.intent.set(row.nearest_intent);intentOptions();$('rationale').value=row.rationale;$('query-text').textContent=row.text;$('sample-id').textContent=row.sample_id;$('partition').textContent=row.partition||row.source_partition;$('query-number').textContent='Annotation '+index+' · '+(index+1)+' of '+rows.length;displayStamp(row);$('jump-id').max=String(rows.length-1);$('previous').disabled=index===0;$('next').disabled=index===rows.length-1;status(row.annotated_at?(row._complete?'Saved · complete':'Saved · draft'):'Ready to annotate');error('');await api('/api/position',{dataset,sample_id:row.sample_id});config.positions[dataset]=row.sample_id;}
async function load(id){await flush();const response=await api('/api/rows?dataset='+encodeURIComponent(id));dataset=id;rows=response.rows;dirty=false;localStorage.setItem('annotation-sheet',id);$('sheet').value=id;$('file-location').textContent='data/annotation/'+({first_pass:'first_pass.csv',consistency:'consistency_blind.csv',adjudication:'adjudication.csv'}[id]);$('editor').hidden=!rows.length;$('empty-state').hidden=!!rows.length;progress();for(const button of ['previous','next','next-incomplete'])$(button).disabled=!rows.length;if(rows.length){let target=rows.findIndex(r=>r.sample_id===config.positions[id]);if(target<0)target=rows.findIndex(r=>!r._complete);await show(Math.max(0,target));}else status('Empty sheet');}
function run(action){action().catch(e=>error(e.message));}
(async()=>{try{config=await api('/api/bootstrap');$('timezone').textContent=config.timezone_label;
  combos.scope=new Combo('scope',changed);combos.domain=new Combo('domain',changed);combos.intent=new Combo('intent',changed);
  combos.scope.setOptions(config.scopes.map(value=>({value,label:{clearly_unsupported:'Clearly unsupported',overlapping_supported:'Overlapping supported',ambiguous:'Ambiguous'}[value]})));combos.domain.setOptions(config.domains.map(value=>({value,label:{banking:'Banking',unrelated:'Unrelated',uncertain:'Uncertain'}[value]})));
  for(const sheet of config.sheets){const option=document.createElement('option');option.value=sheet.id;option.textContent=sheet.title;$('sheet').append(option);}
  $('rationale').addEventListener('input',changed);
  $('sheet').addEventListener('change',()=>{const selected=$('sheet').value;$('sheet').value=dataset;run(()=>load(selected));});
  $('previous').addEventListener('click',()=>run(()=>show(Math.max(0,index-1))));$('next').addEventListener('click',()=>run(()=>show(Math.min(rows.length-1,index+1))));
  $('next-incomplete').addEventListener('click',()=>run(async()=>{await flush();for(let offset=1;offset<=rows.length;offset++){const target=(index+offset)%rows.length;if(!rows[target]._complete)return show(target);}status('All annotations complete');}));
  $('jump-form').addEventListener('submit',event=>{event.preventDefault();run(async()=>{const value=$('jump-id').value.trim();const target=Number(value);if(!/^\d+$/.test(value)||!Number.isSafeInteger(target)||target>=rows.length)throw new Error('Enter an annotation number from 0 to '+(rows.length-1)+'.');await show(target);});});
  window.addEventListener('beforeunload',event=>{if(dirty||pending){event.preventDefault();event.returnValue='';}});document.addEventListener('visibilitychange',()=>{if(document.hidden&&dirty)flush().catch(()=>{});});
  if(!config.sheets.length)throw new Error('No annotation sheets found. Run the notebook prepare stage first.');const last=localStorage.getItem('annotation-sheet');await load(config.sheets.some(s=>s.id===last)?last:config.sheets[0].id);
}catch(e){error(e.message);status('Could not load','error');}})();

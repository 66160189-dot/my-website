(function(){
  const $ = id => document.getElementById(id);

  const bindRange = (id, displayId, formatter=x=>x) => {
    const el = $(id);
    const disp = $(displayId);
    const update = ()=> disp.textContent = formatter(el.value);
    el.addEventListener('input', update);
    update();
  };

  bindRange('n_stations','val_n_stations');
  bindRange('initial_per_station','val_initial');
  bindRange('capacity_per_station','val_capacity');
  bindRange('arrival_rate','val_arrival');
  bindRange('mean_duration','val_duration');
  bindRange('p_return_same','val_preturn', v => Number(v).toFixed(2));
  bindRange('rebalancing_interval','val_rebal_int', v => v);
  bindRange('rebalancing_move','val_move');
  bindRange('sim_hours','val_simh');

  const runBtn = $('runBtn');
  const resetBtn = $('resetBtn');

  const kpi_service = $('kpi_service');
  const kpi_lost = $('kpi_lost');
  const kpi_empty = $('kpi_empty');
  const kpi_avg = $('kpi_avg');
  const eventlog = $('eventlog');

  let chartAvail=null, chartStations=null;

  function randExp(mean) {
    if (mean<=0) return Infinity;
    return -Math.log(1 - Math.random()) * mean;
  }
  function nextInterarrivalMinutes(lambdaPerHour){
    if(lambdaPerHour<=0) return Infinity;
    const meanMin = 60.0 / lambdaPerHour;
    return randExp(meanMin);
  }

  class EventQueue {
    constructor(){ this.arr = []; }
    push(ev){ this.arr.push(ev); this.arr.sort((a,b)=>a.time-b.time); }
    pop(){ return this.arr.shift(); }
    isEmpty(){ return this.arr.length === 0; }
  }

  // ---------------- Weather Mode ----------------
  const weatherMode = $('weatherMode');
  function applyWeatherMode(mode){
    if(mode === 'normal'){
      $('arrival_rate').value = 4;
      $('mean_duration').value = 15;
    } else if(mode === 'rainy'){
      $('arrival_rate').value = 10;
      $('mean_duration').value = 30;
    } else if(mode === 'sunny'){
      $('arrival_rate').value = 1;
      $('mean_duration').value = 5;
    }
    document.querySelectorAll('input[type=range]').forEach(r => r.dispatchEvent(new Event('input')));
  }
  weatherMode.addEventListener('change', ()=> applyWeatherMode(weatherMode.value));

  // ---------------- Simulation ----------------
  function runSimulation(params){
    const cfg = {...params};
    const simMinutes = cfg.sim_hours*60;
    const stations = [];
    for(let i=0;i<cfg.n_stations;i++){
      stations.push({id:i, available: cfg.initial_per_station, capacity: cfg.capacity_per_station});
    }

    const stats = { total_arrivals:0, served:0, lost:0, rebal_moves:0 };
    const events = [];
    const eq = new EventQueue();

    for(let i=0;i<cfg.n_stations;i++){
      eq.push({time: nextInterarrivalMinutes(cfg.arrival_rate), type:'arrival', station:i});
    }
    if(cfg.rebalancing_on) eq.push({time: cfg.rebalancing_interval*60, type:'rebalance'});

    const sampleInterval = Math.max(1, Math.floor(simMinutes/200));
    const timeseries = [];
    const recordSnapshot = t => {
      const avg = stations.reduce((s,x)=>s+x.available,0)/stations.length;
      timeseries.push({time:t, avg:avg, perStation: stations.map(s=>s.available)});
    };
    recordSnapshot(0);

    while(!eq.isEmpty()){
      const ev = eq.pop();
      if(ev.time > simMinutes) break;
      const t = ev.time;

      if(ev.type==='arrival'){
        const i = ev.station;
        stats.total_arrivals++;
        if(stations[i].available>0){
          stations[i].available--; stats.served++;
          events.push({time:t,event:'borrow_success',station:i});
          eq.push({time: t + randExp(cfg.mean_duration), type:'return', origin:i});
        } else {
          stats.lost++;
          events.push({time:t,event:'borrow_fail',station:i});
        }
        eq.push({time:t+nextInterarrivalMinutes(cfg.arrival_rate),type:'arrival',station:i});
      }
      else if(ev.type==='return'){
        const origin = ev.origin;
        let dest;
        if(Math.random() < cfg.p_return_same) dest = origin;
        else dest = Math.floor(Math.random()*cfg.n_stations);

        if(stations[dest].available < stations[dest].capacity){
          stations[dest].available++; events.push({time:t,event:'return_success',from:origin,to:dest});
        } else {
          let placed=false;
          for(let tries=0; tries<3; tries++){
            const idx=Math.floor(Math.random()*cfg.n_stations);
            if(stations[idx].available<stations[idx].capacity){
              stations[idx].available++; events.push({time:t,event:'return_redirect',from:origin,to:idx}); placed=true; break;
            }
          }
          if(!placed) events.push({time:t,event:'return_overflow',from:origin,to:dest});
        }
      }
      else if(ev.type==='rebalance'){
        if(cfg.rebalancing_on){
          const avg = stations.reduce((s,x)=>s+x.available,0)/stations.length;
          const excess=[], deficit=[];
          for(const s of stations){
            const diff=Math.floor(s.available-avg);
            if(diff>0) excess.push({s,qty:diff});
            else if(diff<0) deficit.push({s,qty:-diff});
          }
          let moved=0;
          for(const ex of excess.sort((a,b)=>b.qty-a.qty)){
            if(moved>=cfg.rebalancing_move) break;
            for(const def of deficit.sort((a,b)=>b.qty-a.qty)){
              if(ex.qty<=0 || def.qty<=0) continue;
              const move=Math.min(ex.qty,def.qty,cfg.rebalancing_move-moved);
              ex.s.available-=move; def.s.available+=move;
              ex.qty-=move; def.qty-=move;
              moved+=move; stats.rebal_moves+=move;
              events.push({time:t,event:'rebalance_move',from:ex.s.id,to:def.s.id,qty:move});
              if(moved>=cfg.rebalancing_move) break;
            }
          }
        }
        eq.push({time:t+cfg.rebalancing_interval*60,type:'rebalance'});
      }

      const lastSample = timeseries.length ? timeseries[timeseries.length-1].time : -1;
      if(t - lastSample >= sampleInterval) recordSnapshot(t);
    }
    recordSnapshot(simMinutes);

    const service_rate = stats.served/Math.max(1,stats.total_arrivals);
    const avgAvailFinal = stations.reduce((s,x)=>s+x.available,0)/stations.length;
    let fracEmptySamples=0;
    timeseries.forEach(snap=>{
      const emptyCount = snap.perStation.filter(x=>x===0).length;
      fracEmptySamples += emptyCount/cfg.n_stations;
    });
    const percentEmptyAvg = (fracEmptySamples/timeseries.length)*100;
    const finalPerStation = stations.map(s=>s.available);

    return {stats, events, timeseries, kpis:{service_rate,lost:stats.lost,percentEmptyAvg,avgAvailFinal,finalPerStation}};
  }

  // ---------------- Display Results ----------------
  function displayResults(res){
    kpi_service.textContent = (res.kpis.service_rate*100).toFixed(1)+'%';
    kpi_lost.textContent = res.kpis.lost;
    kpi_empty.textContent = res.kpis.percentEmptyAvg.toFixed(1)+'%';
    kpi_avg.textContent = res.kpis.avgAvailFinal.toFixed(2);

    // Event log ภาษาไทย
    const evTexts = res.events.slice(0,200).map(e => {
      const t = Math.round(e.time)+' นาที';
      switch(e.event){
        case 'borrow_success': return `เวลา ${t}: ยืมร่มสำเร็จที่สถานี ${e.station+1}`;
        case 'borrow_fail': return `เวลา ${t}: ยืมร่มไม่สำเร็จ (สถานี ${e.station+1} ร่มหมด)`;
        case 'return_success': return `เวลา ${t}: คืนร่มสำเร็จจากสถานี ${e.from+1} → สถานี ${e.to+1}`;
        case 'return_redirect': return `เวลา ${t}: คืนร่มไปสถานีอื่นจาก ${e.from+1} → สถานี ${e.to+1} (สถานีเดิมเต็ม)`;
        case 'return_overflow': return `เวลา ${t}: คืนร่มไม่ได้ สถานีเต็มทั้งหมด จากสถานี ${e.from+1}`;
        case 'rebalance_move': return `เวลา ${t}: ย้ายร่ม ${e.qty} คัน จากสถานี ${e.from+1} → สถานี ${e.to+1}`;
        default: return `เวลา ${t}: เหตุการณ์ไม่รู้จัก`;
      }
    });
    eventlog.textContent = evTexts.join('\n');

    // Charts
    const labels = res.timeseries.map(t=>Math.round(t.time));
    const dataAvg = res.timeseries.map(t=>t.avg);
    if(chartAvail) chartAvail.destroy();
    chartAvail = new Chart($('chartAvailability'),{
      type:'line',
      data:{labels,datasets:[{label:'จำนวนร่มเฉลี่ย',data:dataAvg,fill:true,backgroundColor:'rgba(0,123,255,0.2)',borderColor:'#007bff'}]},
      options:{responsive:true,scales:{x:{title:{display:true,text:'เวลา (นาที)'}},y:{title:{display:true,text:'จำนวนร่มเฉลี่ย'}}}}
    });

    if(chartStations) chartStations.destroy();
    chartStations = new Chart($('chartStations'),{
      type:'bar',
      data:{labels: res.kpis.finalPerStation.map((_,i)=> 'S'+(i+1)), datasets:[{label:'จำนวนร่มสุดท้าย', data:res.kpis.finalPerStation, backgroundColor:'#17a2b8'}]},
      options:{responsive:true,scales:{y:{beginAtZero:true}}}
    });
  }

  // ---------------- Buttons ----------------
  runBtn.addEventListener('click', ()=>{
    runBtn.disabled=true; runBtn.textContent='Running...';
    setTimeout(()=>{
      const params = {
        n_stations:Number($('n_stations').value),
        initial_per_station:Number($('initial_per_station').value),
        capacity_per_station:Number($('capacity_per_station').value),
        arrival_rate:Number($('arrival_rate').value),
        mean_duration:Number($('mean_duration').value),
        p_return_same:Number($('p_return_same').value),
        rebalancing_on:$('rebalancing_on').checked,
        rebalancing_interval:Number($('rebalancing_interval').value),
        rebalancing_move:Number($('rebalancing_move').value),
        sim_hours:Number($('sim_hours').value)
      };
      const res = runSimulation(params);
      displayResults(res);
      runBtn.disabled=false; runBtn.textContent='▶️ เริ่มจำลอง';
    },50);
  });

  resetBtn.addEventListener('click', ()=>{
    $('n_stations').value=12;
    $('initial_per_station').value=8;
    $('capacity_per_station').value=12;
    $('arrival_rate').value=4;
    $('mean_duration').value=15;
    $('p_return_same').value=0.6;
    $('rebalancing_on').checked=true;
    $('rebalancing_interval').value=4;
    $('rebalancing_move').value=10;
    $('sim_hours').value=24;
    weatherMode.value='normal';
    applyWeatherMode('normal');
    document.querySelectorAll('input[type=range]').forEach(r => r.dispatchEvent(new Event('input')));
    kpi_service.textContent='-'; kpi_lost.textContent='-'; kpi_empty.textContent='-'; kpi_avg.textContent='-';
    eventlog.textContent='';
    if(chartAvail) chartAvail.destroy(); if(chartStations) chartStations.destroy();
  });

})();

import {open} from './serve.mjs';import {spawn} from 'child_process';const p=await open('film.html'),cuts=await p.evaluate('CUTS.map(c=>[c[0],c[1]])');
for(const k of process.argv.slice(2).map(Number)){const [a,b]=cuts[k],A=Math.round(a*30),B=Math.round(b*30),t0=Date.now();const f=spawn('ffmpeg',['-v','error','-y','-f','image2pipe','-c:v','mjpeg','-r','30','-i','-','-c:v','libx264','-preset','medium','-crf','13','-pix_fmt','yuv420p','-color_range','tv','-vf','scale=out_color_matrix=bt709:out_range=tv',`seg_${String(k).padStart(2,'0')}.mp4`],{stdio:['pipe','inherit','inherit']});
 for(let i=A;i<B;i++){await p.evaluate(t=>frame(t),i/30+1e-6);const s=await p.screenshot({type:'jpeg',quality:98,optimizeForSpeed:true});if(!f.stdin.write(s))await new Promise(r=>f.stdin.once('drain',r))}
 f.stdin.end();await new Promise(r=>f.on('close',r));console.log(k,B-A,'frames',Math.round((Date.now()-t0)/1000)+' s')}
process.exit(0)

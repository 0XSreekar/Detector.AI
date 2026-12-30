import {open} from './serve.mjs';import fs from 'fs';const p=await open('label.html');
for(const r of ['2.00','2.25','2.50','3.15','4.00']){const d=await p.evaluate(r=>{label(r);return document.getElementById('c').toDataURL('image/png')},r);fs.writeFileSync(`a/hi_${r}.png`,Buffer.from(d.split(',')[1],'base64'))}process.exit(0)

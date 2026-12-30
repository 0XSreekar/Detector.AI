rm -f list.txt; for f in seg_*.mp4; do echo "file $f" >> list.txt; done
ffmpeg -v error -y -f concat -safe 0 -i list.txt -i music.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 17 -maxrate 24M -bufsize 48M -pix_fmt yuv420p -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -af "volume=-1.4dB" -ar 48000 -c:a aac -b:a 256k -movflags +faststart -shortest film.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames:format=duration,size -of csv=p=0 film.mp4

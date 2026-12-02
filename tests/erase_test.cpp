#include "../src/canvas.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
using namespace canvas;
int main(){
  srand(1);
  std::vector<Stroke> st;
  size_t pts=0;
  for(int k=0;k<300;k++){ Stroke s; s.color=k%8; s.size=k%3; int x=rand()%1280,y=rand()%620; for(int i=0;i<40;i++){ x+=rand()%13-6; y+=rand()%13-6; if(x<0)x=0;if(x>1279)x=1279;if(y<0)y=0;if(y>619)y=619; s.add(Pt{(int16_t)x,(int16_t)y}); } pts+=s.pts.size(); st.push_back(std::move(s)); }
  printf("strokes=%zu pts=%zu\n",st.size(),pts);
  auto t0=std::chrono::steady_clock::now();
  int changed=0;
  for(int i=0;i<2000;i++){ float cx=rand()%1280, cy=rand()%620; float r=canvas::ERASER_RADIUS[i%3]; if(eraseCircle(st,cx,cy,r)) changed++;
    // invariant: no path point strictly inside effective radius (+1px rounding slack)
    for(auto&s:st){ float R=r+LINE_WIDTH[s.size]*0.5f-1.5f; for(auto&p:s.pts){ float dx=p.x-cx,dy=p.y-cy; if(dx*dx+dy*dy<R*R && s.pts.size()>0){ printf("FAIL point inside after erase\n"); return 1; } } } }
  auto t1=std::chrono::steady_clock::now();
  size_t n=0; for(auto&s:st) n+=s.pts.size();
  printf("changed=%d strokes=%zu pts=%zu time=%.1fms\n",changed,st.size(),n,std::chrono::duration<double,std::milli>(t1-t0).count());
  // edge cases
  std::vector<Stroke> e; Stroke d; d.add(Pt{100,100}); e.push_back(d); printf("dot erased=%d left=%zu\n",eraseCircle(e,100,100,16),e.size());
  Stroke l; l.size=0; for(int x=0;x<1000;x+=3) l.add(Pt{(int16_t)x,300}); std::vector<Stroke> v; v.push_back(l); eraseCircle(v,500,300,16); printf("line cut into %zu pieces\n",v.size());
  return 0; }

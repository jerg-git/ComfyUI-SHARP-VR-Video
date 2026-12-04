// One thread per 3x3 factor; rotations of columns, no Gram matrix.
extern "C" __global__ void factor_jacobi(const float* m,float* u,float* s,unsigned char* bad,int n){
 int i=blockDim.x*blockIdx.x+threadIdx.x; if(i>=n)return;
 float a[3][3], mag=0.f;
 #pragma unroll
 for(int r=0;r<3;r++)for(int c=0;c<3;c++){float x=m[9*i+3*r+c]; if(!isfinite(x)){bad[i]=1;return;} mag=fmaxf(mag,fabsf(x));a[c][r]=x;}
 if(!(mag>0.f)){bad[i]=1;return;}
 #pragma unroll
 for(int c=0;c<3;c++)for(int r=0;r<3;r++)a[c][r]/=mag;
 for(int sweep=0;sweep<5;sweep++){
  for(int p=0;p<2;p++)for(int q=p+1;q<3;q++){
   float aa=0,bb=0,ab=0; for(int r=0;r<3;r++){aa+=a[p][r]*a[p][r];bb+=a[q][r]*a[q][r];ab+=a[p][r]*a[q][r];}
   float d=bb-aa,den=fabsf(d)+hypotf(d,2.f*ab);
   if(den==0.f)continue;
   float t=2.f*ab/den; if(d<0)t=-t;float c=rsqrtf(1.f+t*t),sn=t*c;
   for(int r=0;r<3;r++){float x=a[p][r],y=a[q][r];a[p][r]=c*x-sn*y;a[q][r]=sn*x+c*y;}
  }
 }
 float z[3]; int order[3]={0,1,2};
 for(int c=0;c<3;c++)z[c]=hypotf(hypotf(a[c][0],a[c][1]),a[c][2]);
 for(int p=0;p<2;p++)for(int q=p+1;q<3;q++)if(z[order[p]]<z[order[q]]){int t=order[p];order[p]=order[q];order[q]=t;}
 for(int c=0;c<3;c++){int k=order[c]; if(!(z[k]>1.17549435e-38f)||!isfinite(z[k]*mag)){bad[i]=1;return;} s[3*i+c]=z[k]*mag;for(int r=0;r<3;r++)u[9*i+3*r+c]=a[k][r]/z[k];}
 for(int p=0;p<2;p++)for(int q=p+1;q<3;q++){float dot=0;for(int r=0;r<3;r++)dot+=u[9*i+3*r+p]*u[9*i+3*r+q];if(!isfinite(dot)||fabsf(dot)>2e-5f){bad[i]=1;return;}}
 bad[i]=0;
}

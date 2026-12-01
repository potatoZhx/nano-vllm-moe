#include <stdint.h>
struct Args { void* runtime; void (*fn)(void*); void* original; int* mode; int layer; };
void dispatch(void* p) {
 struct Args* a=(struct Args*)p;
 int skip=(*a->mode>=101 && a->layer==*a->mode-100)||(*a->mode==1)||(*a->mode==2 && a->layer<=13)||(*a->mode==3 && a->layer>13);
 if(!skip){*(void**)a->original=a->runtime;a->fn(a->original);}
}

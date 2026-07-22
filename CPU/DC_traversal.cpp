#include <omp.h>
#include <bits/stdc++.h>
#include "DC.h"

using namespace std;


void DC_travel_once(void (*userFctPtr)  (char **, DCArgs *, int), char ***userArgs, DCNode *treePtr, bool flag, int t)
{
    int nbParts = treePtr->nbParts;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nbParts; i++)
        if (treePtr->son[i] != nullptr)
        {
            // Initialize the DC arguments
            DCArgs treeArgs;
            DCNode *ptr = treePtr->son[i];
                    
            treeArgs.firstRow  = ptr->firstRow;
            treeArgs.lastRow   = ptr->lastRow+1;

            // Call user sequential function
            userFctPtr (userArgs[flag], &treeArgs, t);    
        }

    if (treePtr->iso != nullptr) 
        DC_travel_once (userFctPtr, userArgs, treePtr->iso, flag, t);
}


void DC_travel_twice(void(*userFctPtrA) (char **, DCArgs *, int), void(*userFctPtrB) (char **, DCArgs *, int),
                            char ***userArgs, DCNode *treePtr, bool flag, int t)
{
    int nbParts = treePtr->nbParts;

    if (treePtr->iso != nullptr) 
        DC_travel_once (userFctPtrA, userArgs, treePtr->iso, flag, t);
    else
    {
        DC_travel_once (userFctPtrA, userArgs, treePtr, flag, t);
        DC_travel_once (userFctPtrA, userArgs, treePtr, !flag, t+1);
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nbParts; i++)
    {
        // Initialize the DC arguments
        DCArgs treeArgs;
        DCNode *ptr = treePtr->son[i];
        
        if (ptr==NULL) continue;
                    
        treeArgs.firstRow  = ptr->firstRow;
        treeArgs.lastRow   = ptr->lastRow+1;
        
        // Call user sequential function
        userFctPtrB  (userArgs[flag], &treeArgs, t);    
    }

    DC_travel_once (userFctPtrA, userArgs, treePtr->iso, !flag, t+1);
}


// Wrapper used to parallel user function
void DC::DC_traversal (void(*userFctPtrA) (char **, DCArgs *, int), void(*userFctPtrB) (char **, 
                                    DCArgs *, int), char ***userArgs, int total)
{
    
    if (total==1)
    {
        DC_travel_once (userFctPtrA, userArgs, treeRoot, 0, 1);
        return;
    }

        
    int nbParts = treeRoot->nbParts;
    if (treeRoot->iso != nullptr)
    {
        DC_travel_once (userFctPtrA, userArgs, treeRoot->iso, 0, 1); 

        int t = 1;
        while(t <= total)
        {
            // cout << t << endl << flush;
            if (t == total)
            {
                #pragma omp parallel for schedule(static)
                for(int i = 0; i < nbParts; i++)
                {
                    // Initialize the DC arguments
                    DCArgs treeArgs;
                    DCNode *treePtr = treeRoot->son[i];
                    
                    if (treePtr==NULL) continue;
                    
                    treeArgs.firstRow  = treePtr->firstRow;
                    treeArgs.lastRow   = treePtr->lastRow+1;
                    
                    // Call user sequential function
                    userFctPtrA (userArgs[0], &treeArgs, t);  
                }
                break;
            }
            else
            {
                #pragma omp parallel for schedule(static)
                for(int i = 0; i < nbParts; i++)
                {
                    // Initialize the DC arguments
                    DCArgs treeArgs;
                    DCNode *treePtr = treeRoot->son[i];
                    
                    if (treePtr==NULL) continue;
                    
                    treeArgs.firstRow  = treePtr->firstRow;
                    treeArgs.lastRow   = treePtr->lastRow+1;
                    
                    // Call user sequential function
                    userFctPtrB (userArgs[0], &treeArgs, t);  
                }
                t += 2;
            }
            // cout << t << endl << flush;

            if (t > total)
                DC_travel_once (userFctPtrA, userArgs, treeRoot->iso, 1, t-1); 
            else
                DC_travel_twice(userFctPtrA, userFctPtrB, userArgs, treeRoot->iso, 1, t-1);
        }
            // cout << t << endl << flush;
    }
    else
    {
        for(int t = 0; t < total; t++)
        {
            #pragma omp parallel for schedule(static)
            for(int i = 0; i < nbParts; i++)
            {
                // Initialize the DC arguments
                DCArgs treeArgs;
                DCNode *treePtr = treeRoot->son[i];

                if (treePtr==NULL) continue;
                
                treeArgs.firstRow  = treePtr->firstRow;
                treeArgs.lastRow   = treePtr->lastRow+1;
                
                // Call user sequential function
                userFctPtrA (userArgs[t&1], &treeArgs, t+1);  
            }
        }
    }
    
}


// Wrapper used to parallel user function
void DC::DC_traversal_level (void(*userFctPtrA) (char **, DCArgs *, int), void(*userFctPtrB) (char **, DCArgs *, int), char ***userArgs, int total)
{
    if (total == 1)
    {
        DC_travel_once (userFctPtrA, userArgs, treeRoot, 0, 1);
        return;
    }

    int nbParts = treeRoot->nbParts;
    
    if (treeRoot->iso != nullptr)
    {
        DCNode *firstLevelPtr = treeRoot->iso;
        // initial the 0-th level
        #pragma omp parallel for schedule(guided)
        for(int i = 0; i < nbParts; i++)
        {   
            DCNode *treePtr = treeRoot->son[i];
            if (treePtr == nullptr) continue;
            for(int j = 0; j < min(total, LEVEL); j++)
            {
                if (j&1)
                {
                    for(int k = LEVEL-1; k >= j; k--)
                    {
                        DCArgs treeArgs;
                        treeArgs.firstRow  = treePtr->level_offset[k];
                        treeArgs.lastRow   = treePtr->level_offset[k+1];
                        userFctPtrA (userArgs[1], &treeArgs, j+1);  
                    }
                }
                else
                {
                    for(int k = j; k < LEVEL; k++)
                    {
                        DCArgs treeArgs;
                        treeArgs.firstRow  = treePtr->level_offset[k];
                        treeArgs.lastRow   = treePtr->level_offset[k+1];
                        userFctPtrA (userArgs[0], &treeArgs, j+1);  
                    }
                }
            }
        }

        // begin to iterations
        for(int t = 0; t + 1 < total; t += 2)
        {
            // compute the first and second level twice
            DC_travel_twice(userFctPtrA, userFctPtrB, userArgs, firstLevelPtr, 0, t+1);

            // compute all the sub-level of the 0-th level twice
            #pragma omp parallel for schedule(guided)
            for(int i = 0; i < nbParts; i++)
            {
                DCNode *treePtr = treeRoot->son[i];
                if (treePtr == nullptr) continue;
                for(int j = 0; j < LEVEL; j++)
                {
                    DCArgs treeArgs;
                    treeArgs.firstRow  = treePtr->level_offset[j];
                    treeArgs.lastRow   = treePtr->level_offset[j+1];

                    if (t + j + 2 == total)
                    {
                        userFctPtrA (userArgs[!(j&1)], &treeArgs, t+j+2);  
                        break;
                    }
                    userFctPtrB (userArgs[!(j&1)], &treeArgs, t+j+2);
                }
            }
        }

        // if odd, compute the first and the second level for the last time
        if (total & 1)
            DC_travel_once(userFctPtrA, userArgs, firstLevelPtr, 0, total);
    }
    else
    {
        for(int t = 0; t < total; t++)
        {
            #pragma omp parallel for schedule(static)
            for(int i = 0; i < nbParts; i++)
            {
                // Initialize the DC arguments
                DCArgs treeArgs;
                DCNode *treePtr = treeRoot->son[i];

                if (treePtr==NULL) continue;
                
                treeArgs.firstRow  = treePtr->firstRow;
                treeArgs.lastRow   = treePtr->lastRow+1;
                
                // Call user sequential function
                userFctPtrA (userArgs[t&1], &treeArgs, t+1);
            }
        }
    }

}
